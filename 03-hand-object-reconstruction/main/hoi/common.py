"""공유 좌표 변환, 제출 I/O, 마스크 역할 및 모델 재사용 수명 관리."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile

from scipy.spatial.transform import Rotation, Slerp
import numpy as np

VIDEO_IDS = ("easy_01", "easy_02", "normal_01", "normal_02", "hard_01", "hard_02")
FRAME_COUNTS = dict(zip(VIDEO_IDS, (131, 451, 321, 331, 601, 481)))
PREFIX = "HOI_RESULT "
MODEL_POOL = None


def decode_rot6d(x):
    """회전의 첫 두 행을 정규직교화해 3×3 회전행렬을 복원한다."""
    x = np.asarray(x, dtype=np.float64)
    a, b = x[..., :3], x[..., 3:]
    if np.any(np.linalg.norm(a, axis=-1) < 1e-8):
        raise ValueError("The first rot6d row has zero length")
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    if np.any(np.linalg.norm(b, axis=-1) < 1e-8):
        raise ValueError("The two rot6d rows are parallel")
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], axis=-2)


def encode_rot6d(r):
    """회전행렬의 첫 두 행을 제출 형식의 6차원 벡터로 펼친다."""
    return np.asarray(r)[..., :2, :].reshape(*np.asarray(r).shape[:-2], 6)


def interpolate(values, valid, rotations=False):
    """회전은 SO(3) SLERP, 이동은 선형 보간. 양 끝은 가장 가까운 추정 사용."""
    values = np.asarray(values, dtype=np.float64)
    good = np.flatnonzero(valid)
    if len(good) == 0:
        raise ValueError("Interpolation requires at least one valid estimate")
    times = np.arange(len(values))
    if rotations:
        if len(good) == 1:
            return np.repeat(values[good], len(values), axis=0)
        return Slerp(good, Rotation.from_matrix(values[good]))(
            np.clip(times, good[0], good[-1])
        ).as_matrix()
    flat = values.reshape(len(values), -1)
    return np.stack(
        [np.interp(times, good, flat[good, j]) for j in range(flat.shape[1])], axis=1
    ).reshape(values.shape)


def center_mesh(mesh, rotations=None, translations=None):
    """메시 중심을 원점으로 옮기고 카메라 좌표의 꼭짓점이 유지되도록 이동 벡터를 보정한다."""
    mesh = mesh.copy()
    c = mesh.centroid.copy()  # 꼭짓점 평균이 아닌 면적 가중 표면 중심
    mesh.vertices -= c
    if rotations is None:
        return mesh, c
    return mesh, np.asarray(translations) + np.einsum("fij,j->fi", rotations, c)


def backproject(depth, k, mask):
    """마스크 안에서 양의 유효 깊이가 있는 픽셀을 카메라 좌표의 3차원 점으로 변환한다."""
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    return np.column_stack(
        [(x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z]
    )


def fixed_intrinsics(ks):
    """프레임별 내부행렬의 중앙값으로 영상 전체에 사용할 카메라를 정한다."""
    k = np.median(np.asarray(ks), axis=0)
    k[0, 1] = k[1, 0] = 0
    k[2] = [0, 0, 1]
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    return k


def initial_scale(mesh, cloud):
    """부분 관측의 강건한 지름 / 전체 메시 지름. 가려짐에 편향되는 초기값일 뿐이다."""
    if len(cloud) < 20:
        raise ValueError("Not enough valid depth pixels to initialize object scale")
    extent = np.percentile(cloud, 95, axis=0) - np.percentile(cloud, 5, axis=0)
    scale = np.linalg.norm(extent) / np.linalg.norm(mesh.extents)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Failed to initialize object scale")
    return float(scale)


@dataclass(frozen=True)
class HandMaskRoles:
    """원본 평가 관측 / MANO를 맞출 영역 / 물체를 가릴 인체 영역.

    raw/occluder는 원래 포인트 마스크, fit은 독립 RGB 의미 분할과의 교집합이다.
    독립 복사와 읽기 전용 배열로 역할 간 수정 전파를 방지한다.
    """

    raw: np.ndarray
    fit: np.ndarray
    occluder: np.ndarray

    def __post_init__(self):
        shape = None
        for name in ("raw", "fit", "occluder"):
            value = np.asarray(getattr(self, name))
            if value.ndim != 2 or value.dtype != np.bool_:
                raise ValueError("Hand mask roles must be 2D boolean arrays")
            if shape is not None and value.shape != shape:
                raise ValueError("Hand mask roles must have the same resolution")
            shape = value.shape
            value = value.copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@lru_cache(maxsize=6)
def _hand_fit_manifest(path, mtime_ns, ctime_ns, size):
    """손 정합 마스크를 생성한 기록을 읽는다."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_hand_mask_roles(cache, frame):
    """출처가 확인된 fit만 사용한다. 없거나 오래된 관측을 raw로 대체하지 않는다."""
    from PIL import Image

    folder = Path(cache) / "sam3"
    raw_bytes = (folder / "hand" / f"{frame:06d}.png").read_bytes()
    with Image.open(BytesIO(raw_bytes)) as image:
        raw = np.array(image) > 0
    manifest_path = folder / "hand_fit.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Missing hand fit observations. Run the sam3 stage first")
    stat = manifest_path.stat()
    manifest = _hand_fit_manifest(
        str(manifest_path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size
    )
    if manifest.get("method") != "sam3_semantic_hand_intersection":
        raise ValueError("Unexpected hand fit observation protocol")
    record = manifest["frames"][str(frame)]
    fit_bytes = (folder / "hand_fit" / f"{frame:06d}.png").read_bytes()
    for name, content in (("raw", raw_bytes), ("fit", fit_bytes)):
        if hashlib.sha256(content).hexdigest() != record[f"{name}_sha256"]:
            raise ValueError(
                f"Hand fit source mismatch at frame {frame}: {name}. Rerun the sam3 stage"
            )
    with Image.open(BytesIO(fit_bytes)) as image:
        fit = np.array(image) > 0
    if fit.shape != raw.shape or (fit & ~raw).any():
        raise ValueError("The hand fit mask must be a subset of the raw mask at the same resolution")
    return HandMaskRoles(raw=raw, fit=fit, occluder=raw)


def frame_paths(directory):
    """영상의 프레임 경로를 처리 순서대로 반환한다."""
    paths = sorted(Path(directory).glob("*.jpg"))
    if not paths or [p.name for p in paths] != [
        f"{i:06d}.jpg" for i in range(len(paths))
    ]:
        raise ValueError(f"Frames must be consecutive starting at 000000.jpg: {directory}")
    return paths


def make_mano(directory, device="cpu", rotations=False):
    """요청한 장치와 회전 표현에 맞는 오른손 MANO 모델을 생성한다."""
    import smplx

    if not (Path(directory) / "MANO_RIGHT.pkl").is_file():
        raise FileNotFoundError(f"The official MANO_RIGHT.pkl is required in {directory}")
    cls = smplx.MANOLayer if rotations else smplx.MANO
    model = cls(str(directory), is_rhand=True, use_pca=False, flat_hand_mean=True).to(
        device
    )
    model.requires_grad_(False)
    return model


def mano_forward(model, pose, transl, betas):
    """MANO 자세와 형상, 이동으로 카메라 좌표의 손 정점과 관절을 계산한다."""
    return model(
        global_orient=pose[:, :3],
        hand_pose=pose[:, 3:],
        transl=transl,
        betas=betas[None].expand(len(pose), -1),
    )


def validate(path, mano_dir=None, expected_frames=None):
    """제출 JSON과 메시의 형식 및 좌표를 검사하고, 모델 경로가 주어지면 MANO 형상을 재계산한다."""
    import trimesh

    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["format_version"] != "1.0" or d["video_id"] != path.stem:
        raise ValueError("Invalid format_version or video_id does not match the filename")
    f = d["num_frames"]
    official_frames = FRAME_COUNTS.get(d["video_id"])
    if official_frames is not None and f != official_frames:
        raise ValueError(
            f"Incorrect frame count for {d['video_id']}: expected {official_frames} frames under the 2026-11-16 ID mapping"
        )
    if (
        type(f) is not int
        or f <= 0
        or (expected_frames is not None and f != expected_frames)
    ):
        raise ValueError("Frame count mismatch")
    shapes = {
        "intrinsics": (3, 3),
        "mano.pose": (f, 48),
        "mano.transl": (f, 3),
        "mano.betas": (10,),
        "mano.vertices": (f, 778, 3),
        "mano.joints": (f, 16, 3),
        "object.rot6d": (f, 6),
        "object.transl": (f, 3),
    }
    arrays = {}
    for key, shape in shapes.items():
        v = d
        for part in key.split("."):
            v = v[part]
        a = np.asarray(v, dtype=np.float64)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(
                f"{key}: invalid shape or nonfinite values, shape={a.shape}, expected={shape}"
            )
        arrays[key] = a
    k = arrays["intrinsics"]
    if (
        min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 1] != 0
        or k[1, 0] != 0
    ):
        raise ValueError("Invalid camera intrinsics K")
    r = decode_rot6d(arrays["object.rot6d"])
    if not np.allclose(np.linalg.det(r), 1, atol=1e-5):
        raise ValueError("Invalid object rotation")
    if d["object"]["mesh"] != f"{path.stem}.glb":
        raise ValueError("GLB filename mismatch")
    mesh_path = path.with_suffix(".glb")
    import struct

    raw = mesh_path.read_bytes()
    if len(raw) > 50_000_000 or len(raw) < 20:
        raise ValueError("GLB must be at least 20 bytes and at most 50 MB")
    magic, version, length, chunk_size, chunk_type = struct.unpack("<5I", raw[:20])
    if (magic, version, length, chunk_type) != (0x46546C67, 2, len(raw), 0x4E4F534A):
        raise ValueError("Expected a self-contained binary glTF 2.0 file")
    header = json.loads(raw[20 : 20 + chunk_size])
    if any(
        "uri" in item for key in ("buffers", "images") for item in header.get(key, [])
    ):
        raise ValueError("External URIs are not allowed in the GLB")
    scene = trimesh.load(mesh_path, force="scene", process=False)
    if len(scene.geometry) != 1 or len(scene.graph.nodes_geometry) != 1:
        raise ValueError("GLB must contain a single mesh")
    for node in scene.graph.nodes_geometry:
        if not np.allclose(scene.graph[node][0], np.eye(4), atol=1e-7):
            raise ValueError("GLB contains a nonidentity node transform")
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if (
        len(mesh.faces) == 0
        or not np.isfinite(mesh.vertices).all()
        or np.abs(mesh.centroid).max() >= 1e-3
    ):
        raise ValueError("Invalid mesh or surface centroid offset of at least 1 mm")
    if len(mesh.faces) > 10_000 or len(mesh.vertices) > 30_000:
        raise ValueError("GLB must contain at most 10,000 faces and 30,000 vertices")
    if not 0.01 <= np.linalg.norm(mesh.extents) <= 1.0:
        raise ValueError("GLB bounding-box diagonal must be between 0.01 and 1.0 m")
    # GLB 재질 경계의 중복 정점을 합친 뒤 위상 조건을 검사한다.
    topology = mesh.copy()
    topology.merge_vertices()
    if (
        not topology.is_watertight
        or not topology.is_winding_consistent
        or topology.volume <= 0
    ):
        raise ValueError("GLB must have a closed, outward-facing surface")
    if len(topology.split(only_watertight=False, repair=False)) != 1:
        raise ValueError("GLB contains disconnected components or an internal shell")
    if (arrays["mano.vertices"][..., 2] <= 0).any() or (
        arrays["object.transl"][:, 2] <= 0
    ).any():
        raise ValueError("Hand or object geometry lies behind the camera")
    max_error = None
    if mano_dir is not None:
        import torch

        model = make_mano(mano_dir)
        errors = []
        with torch.no_grad():
            for start in range(0, f, 64):
                sl = slice(start, start + 64)
                out = mano_forward(
                    model,
                    torch.tensor(arrays["mano.pose"][sl], dtype=torch.float32),
                    torch.tensor(arrays["mano.transl"][sl], dtype=torch.float32),
                    torch.tensor(arrays["mano.betas"], dtype=torch.float32),
                )
                errors.extend(
                    [
                        np.abs(
                            out.vertices.numpy() - arrays["mano.vertices"][sl]
                        ).max(),
                        np.abs(out.joints.numpy() - arrays["mano.joints"][sl]).max(),
                    ]
                )
        max_error = float(max(errors))
        if max_error >= 1e-4:
            raise ValueError(f"MANO forward mismatch: {max_error} m")
    return {
        "video_id": d["video_id"],
        "frames": f,
        "centroid_error_m": float(np.abs(mesh.centroid).max()),
        "mano_forward_error_m": max_error,
        "mano_checked": mano_dir is not None,
        "mesh_watertight": bool(topology.is_watertight),
        "mesh_faces": len(mesh.faces),
        "mesh_vertices": len(mesh.vertices),
        "mesh_bytes": len(raw),
    }


def require_prepared_mesh(mesh):
    """내보내기에서 형상을 바꾸지 않고 앞 단계의 제출 표면 계약을 확인한다."""
    if (
        len(mesh.faces) > 10_000
        or len(mesh.vertices) > 30_000
        or not mesh.is_watertight
        or not mesh.is_winding_consistent
        or mesh.volume <= 0
        or len(mesh.split(only_watertight=False, repair=False)) != 1
    ):
        raise ValueError(
            "Shared SAM3D mesh is not ready. Rerun the sam3d stage"
        )


def publish_result_pair(candidate_path, results):
    """완성된 JSON/GLB를 함께 게시하고 파일 교체 예외 시 이전 쌍을 복원한다."""
    candidate_path, results = Path(candidate_path), Path(results)
    files = [candidate_path.with_suffix(".glb"), candidate_path]
    if not all(path.is_file() for path in files):
        raise FileNotFoundError("Result JSON/GLB pair is incomplete")
    data = json.loads(candidate_path.read_text(encoding="utf-8"))
    if data["object"]["mesh"] != files[0].name:
        raise ValueError("Result mesh reference must match the exported filename")
    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=results) as temporary:
        staging = Path(temporary)
        replaced = []
        for path in files:
            shutil.copy2(path, staging / path.name)
            destination = results / path.name
            if destination.exists():
                shutil.copy2(destination, staging / (path.name + ".previous"))
        try:
            for path in files:
                os.replace(staging / path.name, results / path.name)
                replaced.append(path.name)
        except BaseException:
            for name in reversed(replaced):
                previous = staging / (name + ".previous")
                if previous.exists():
                    os.replace(previous, results / name)
                else:
                    (results / name).unlink()
            raise
    return results / candidate_path.name


def hand_geometry_from_state(state, model, batch_size=64):
    """영상 전체가 공유하는 손 형상과 프레임별 자세로 정점과 관절을 배치 계산한다."""
    import torch

    verts, joints = [], []
    device = next(model.buffers()).device
    with torch.no_grad():
        for i in range(0, len(state["pose"]), batch_size):
            sl = slice(i, i + batch_size)
            out = mano_forward(
                model,
                torch.as_tensor(state["pose"][sl], dtype=torch.float32, device=device),
                torch.as_tensor(
                    state["hand_t"][sl], dtype=torch.float32, device=device
                ),
                torch.as_tensor(state["betas"], dtype=torch.float32, device=device),
            )
            verts.append(out.vertices.cpu().numpy())
            joints.append(out.joints.cpu().numpy())
    return np.concatenate(verts), np.concatenate(joints)


def export_result(out_dir, video_id, state, mesh, k, model, batch_size=64, hand_geometry=None):
    """최종 MANO 파라미터에서 표면/관절을 재계산하고, GLB 재로딩 후 검사한다."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_prepared_mesh(mesh)
    mesh, t = center_mesh(mesh, state["object_R"], state["object_t"])
    if hand_geometry is None:
        hand_geometry = hand_geometry_from_state(state, model, batch_size)
    verts, joints = hand_geometry
    rnd = lambda a: np.asarray(a, dtype=np.float64).round(5).tolist()
    d = {
        "format_version": "1.0",
        "video_id": video_id,
        "num_frames": len(state["pose"]),
        "intrinsics": rnd(k),
        "mano": {
            "pose": rnd(state["pose"]),
            "transl": rnd(state["hand_t"]),
            "betas": rnd(state["betas"]),
            "vertices": rnd(verts),
            "joints": rnd(joints),
        },
        "object": {
            "mesh": f"{video_id}.glb",
            "rot6d": rnd(encode_rot6d(state["object_R"])),
            "transl": rnd(t),
        },
    }
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out_dir) as temporary:
        path = Path(temporary) / f"{video_id}.json"
        mesh.export(path.with_suffix(".glb"))
        path.write_text(
            json.dumps(d, separators=(",", ":"), allow_nan=False), encoding="utf-8"
        )
        return publish_result_pair(path, out_dir)


def shared_model(ctx, name, factory, close=None):
    """실행 문맥에 연결된 모델 풀을 통해 모델을 가져온다."""
    if MODEL_POOL is None:
        return factory()
    identity = json.dumps(
        {"model": name, "root": ctx["root"], "config": ctx["config"]}, sort_keys=True
    )
    key = name + ":" + hashlib.sha256(identity.encode()).hexdigest()
    return MODEL_POOL.get(key, factory, close)


def resolve(ctx, value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(ctx["root"]) / p


def model_setup(ctx, name):
    """모델 저장소를 작업 디렉터리와 모듈 탐색 경로로 설정한다."""
    spec = ctx["config"]["models"][name]
    repo = resolve(ctx, spec["repo"])
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    return spec, repo, Path(ctx["cache"])


def seed_everything(seed):
    """실행에 사용하는 난수 생성기를 같은 시드로 초기화한다."""
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class ModelPool:
    """영상 사이에서 모델을 재사용하면서 모델 생성 시의 난수 상태 변화도 재현한다."""
    def __init__(self):
        self.entries = {}
        self.events = []

    def get(self, key, factory, close=None):
        import torch

        if key not in self.entries:
            value = factory()
            # 새 프로세스에서 모델 생성이 소비하던 난수까지 재현한다.
            state = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            )
            self.entries[key] = (value, state, close)
            self.events.append({"model": key, "action": "load"})
        else:
            value, state, _ = self.entries[key]
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])
            if state[3] is not None:
                torch.cuda.set_rng_state_all(state[3])
            self.events.append({"model": key, "action": "reuse"})
        return self.entries[key][0]

    def close(self):
        try:
            for value, _, close in self.entries.values():
                if close is not None:
                    close(value)
        finally:
            self.entries.clear()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stage_sources(root, stage):
    """단계 실행에 직접 쓰이는 소스. 다른 모델/CLI 변경은 추론을 무효화하지 않는다."""
    names = ["worker.py", "hoi/__init__.py", "hoi/common.py", f"hoi/{stage}.py"]
    if stage == "postprocess":
        names.append("hoi/haptic.py")
    return [root / "main" / name for name in names]


def camera_to_clip(vertices, k, image_size):
    """기존 FoundationPose/평가 연결의 projection layout을 그대로 보존한다."""
    import torch

    width, height = (int(value) for value in image_size)
    z = vertices[..., 2]
    u = k[0, 0] * vertices[..., 0] / z + k[0, 2]
    v = k[1, 1] * vertices[..., 1] / z + k[1, 2]
    x = (2 * u / width - 1) * z
    y = (1 - 2 * v / height) * z
    depth = (1000.001 / 999.999) * z - 2 / 999.999
    return torch.stack((x, y, depth, z), dim=-1)
