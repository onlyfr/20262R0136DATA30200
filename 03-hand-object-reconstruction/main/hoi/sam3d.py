"""대표 프레임에서 물체 메시를 생성하고 관측 깊이로 초기 크기를 정한다."""

from pathlib import Path
import builtins
import json
import os
import shutil
import subprocess
import sys

from PIL import Image
from hydra.utils import get_method, instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
import numpy as np

from .common import (
    backproject,
    center_mesh,
    initial_scale,
    load_hand_mask_roles,
    resolve,
    model_setup,
    shared_model,
    sha256,
)


def _blocked_callables():
    # 공식 notebook/inference.py의 금지 목록과 동일. OS별 미제공 함수는 생략한다.
    functions = {
        builtins.exec,
        builtins.eval,
        builtins.__import__,
        builtins.help,
        subprocess.Popen,
        shutil.rmtree,
        shutil.move,
    }
    for module, names in (
        (
            os,
            (
                "kill",
                "system",
                "putenv",
                "remove",
                "removedirs",
                "rmdir",
                "fchdir",
                "setuid",
                "fork",
                "forkpty",
                "killpg",
                "rename",
                "renames",
                "truncate",
                "replace",
                "unlink",
                "fchmod",
                "fchown",
                "chmod",
                "chown",
                "chroot",
                "lchown",
                "getcwd",
                "chdir",
            ),
        ),
        (shutil, ("chown",)),
    ):
        functions.update(
            getattr(module, name) for name in names if hasattr(module, name)
        )
    return functions


def check_hydra_safety(config):
    """공식 허용 namespace 및 금지 함수 검사를 중첩된 설정 전체에 적용한다."""
    blocked = _blocked_callables()
    pending = [config]
    while pending:
        node = pending.pop()
        if isinstance(node, DictConfig):
            if "_target_" in node:
                target = node["_target_"]
                if (
                    not isinstance(target, str)
                    or target.split(".", 1)[0]
                    not in {"sam3d_objects", "torch", "torchvision", "moge"}
                    or get_method(target) in blocked
                ):
                    raise RuntimeError(f"Hydra target is not allowed: {target!r}")
            pending.extend(node.values())
        elif isinstance(node, ListConfig):
            pending.extend(node)


def load_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


class Inference:
    """공식 Inference와 같은 초기화 및 pipeline.run 인자를 사용한다."""

    def __init__(self, config_file, compile=False):
        os.environ["LIDRA_SKIP_INIT"] = "true"
        if sys.platform == "win32":
            # DINOv2는 SAM3D의 ATTN_BACKEND와 별개로 xFormers를 자동 선택한다.
            # Windows/5070 Ti에서 해당 CUDA 커널이 실패해 공식 PyTorch fallback을 쓴다.
            # Hydra 설정 검사/instantiate보다 먼저 지정해야 DINO 최초 import에 반영된다.
            os.environ["XFORMERS_DISABLED"] = "1"
        os.environ.setdefault("ATTN_BACKEND", "sdpa")
        os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
        path = Path(config_file).resolve()
        config = OmegaConf.load(path)
        config.rendering_engine = "pytorch3d"
        config.compile_model = compile
        config.workspace_dir = str(path.parent)
        check_hydra_safety(config)
        self._pipeline = instantiate(config)

    def merge_mask_to_rgba(self, image, mask):
        image = np.asarray(image)
        mask = np.asarray(mask)
        if image.ndim != 3 or image.shape[2] < 3 or mask.shape != image.shape[:2]:
            raise ValueError("SAM3D RGB image and 2D mask must have the same resolution")
        alpha = mask.astype(np.uint8) * 255
        return np.concatenate([image[..., :3], alpha[..., None]], axis=-1)

    def __call__(self, image, mask, seed=None, pointmap=None):
        return self._pipeline.run(
            self.merge_mask_to_rgba(image, mask),
            None,
            seed,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=False,
            use_vertex_color=True,
            stage1_inference_steps=None,
            pointmap=pointmap,
        )


def run(ctx):
    """대표 프레임의 RGB와 물체 마스크로 메시를 복원해 추적과 제출에 쓸 표면을 저장한다."""
    import trimesh

    spec, repo, cache = model_setup(ctx, "sam3d")
    if sys.platform == "win32":
        inference_class, image_loader = Inference, load_image
    else:
        sys.path.insert(0, str(repo / "notebook"))
        from inference import Inference as inference_class, load_image as image_loader
    t = ctx["prompts"]["representative_frame"]
    image = image_loader(str(Path(ctx["frames"]) / f"{t:06d}.jpg"))
    mask = np.asarray(Image.open(cache / "sam3" / "object" / f"{t:06d}.png")) > 0
    model = shared_model(
        ctx,
        "sam3d",
        lambda: inference_class(str(resolve(ctx, spec["checkpoint"])), compile=False),
    )
    pred = model(image, mask, seed=ctx["config"]["seed"])
    raw = pred["glb"]
    if raw is None:
        raise ValueError("SAM3D produced no triangle mesh")
    # GLB의 노드 변환을 정점에 적용해 하나의 메시 좌표계로 합친다.
    if isinstance(raw, trimesh.Scene):
        mesh = (
            raw.to_geometry()
            if hasattr(raw, "to_geometry")
            else raw.dump(concatenate=True)
        )
    else:
        mesh = raw.copy()
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("SAM3D output is not a triangle mesh")
    mesh, center = center_mesh(mesh)
    k = np.load(cache / "moge" / "K.npy")
    with np.load(cache / "moge" / "raw" / f"{t:06d}.npz") as d:
        hand_occluder = load_hand_mask_roles(cache, t).occluder
        cloud = backproject(d["depth"], k, mask & ~hand_occluder & d["valid"])
    scale = initial_scale(mesh, cloud)
    mesh.vertices *= scale
    output = cache / "sam3d"
    output.mkdir(parents=True, exist_ok=True)
    mesh = prepare_object_mesh(output, mesh)
    (output / "initialization.json").write_text(
        json.dumps(
            {
                "scale": scale,
                "source_center": center.tolist(),
                "watertight": bool(mesh.is_watertight),
                "representative_frame": t,
            }
        ),
        encoding="utf-8",
    )


def submission_mesh(mesh):
    """제출용 외부 주 표면을 1만 면 이하로 단순화한다. 물리 크기는 변경하지 않는다."""
    import trimesh

    mesh = mesh.copy()
    mesh.merge_vertices()
    parts = mesh.split(only_watertight=False, repair=False)
    if not len(parts):
        raise ValueError("Empty object mesh")
    # 표면적이 가장 큰 연결 성분을 객체 주 표면으로 사용한다.
    mesh = max(parts, key=lambda part: part.area).copy()
    mesh.fix_normals()
    if not mesh.is_watertight:
        raise ValueError("The main surface is open. Automatic hole filling is disabled")
    if len(mesh.faces) > 10_000:
        source = mesh
        mesh = source.simplify_quadric_decimation(face_count=10_000, aggression=3)
        # GLB에 저장되는 float32 정점 위치에서 원본 외곽 표면의 RGBA를 보간한다.
        # 단순화가 버리는 색을 FP의 렌더 RGB 입력까지 그대로 전달하기 위함이다.
        queries = np.asarray(mesh.vertices, dtype=np.float32).astype(np.float64)
        closest, _, triangle = trimesh.proximity.closest_point(source, queries)
        barycentric = trimesh.triangles.points_to_barycentric(
            source.triangles[triangle], closest
        )
        barycentric = np.maximum(barycentric, 0)
        barycentric /= barycentric.sum(axis=1, keepdims=True)
        colors = np.einsum(
            "ni,nij->nj",
            barycentric,
            np.asarray(source.visual.vertex_colors)[source.faces[triangle]],
        )
        if not np.isfinite(colors).all():
            raise ValueError("Failed to transfer vertex colors from the source surface")
        mesh.visual.vertex_colors = np.rint(colors).clip(0, 255).astype(np.uint8)
    # 닫힌 메시도 단순화 과정에서 작은 조각으로 갈라질 수 있어 연결 성분을 다시 고른다.
    # 이때 구멍을 메우거나 물체 크기를 바꾸지는 않는다.
    components = mesh.split(only_watertight=False, repair=False)
    if len(components) > 1:
        mesh = max(components, key=lambda part: part.area).copy()
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    if (
        len(mesh.faces) > 10_000
        or len(mesh.vertices) > 30_000
        or not mesh.is_watertight
        or not mesh.is_winding_consistent
        or mesh.volume <= 0
    ):
        raise ValueError("Submission mesh failed size or closure validation after simplification")
    return mesh

def prepare_object_mesh(output, mesh):
    """크기 초기화가 끝난 원본을 보존하고 모든 후속 단계의 공통 표면을 확정한다."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mesh.export(output / "object_raw.glb")
    prepared = submission_mesh(mesh)
    prepared.export(output / "object.glb")
    (output / "mesh_preparation.json").write_text(
        json.dumps(
            {
                "operation": "largest_area_component_then_quadric_decimation_then_largest_area_component",
                "appearance": "closest_outer_triangle_barycentric_vertex_rgba",
                "raw_faces": len(mesh.faces),
                "prepared_faces": len(prepared.faces),
                "raw_sha256": sha256(output / "object_raw.glb"),
                "prepared_sha256": sha256(output / "object.glb"),
                "scale_and_local_origin": "preserved; export centering is compensated in pose",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return prepared
