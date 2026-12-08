"""관측 구성, 손·물체 공동 최적화와 제출 결과 검증."""

from pathlib import Path
import json
import shutil

from PIL import Image
from scipy.spatial.transform import Rotation
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import warp as wp

from .common import (
    export_result,
    frame_paths,
    make_mano,
    validate,
    backproject,
    encode_rot6d,
    load_hand_mask_roles,
)
from .common import camera_to_clip
from scipy.ndimage import distance_transform_edt
import cv2


def pixel_distance_field(allowed, original_size):
    """축소 마스크 EDT를 원본 픽셀 단위로 계산한다. 임의 gradient 배율은 쓰지 않는다."""
    width, height = original_size
    h, w = allowed.shape
    return distance_transform_edt(~allowed, sampling=(height / h, width / w)).astype(
        np.float32
    )


def projection_loss_pixels(points, k, field, image_size):
    """투영한 점의 마스크 거리장 값과 화면 밖으로 벗어난 거리에 벌점을 준다."""
    z = points[..., 2].clamp_min(1e-4)
    uv = points[..., :2] / z[..., None]
    uv = uv * torch.stack([k[0, 0], k[1, 1]]) + torch.stack([k[0, 2], k[1, 2]])
    # 크기 조정 후의 픽셀 중심을 grid_sample의 align_corners=False 규약에 맞춘다.
    coords = 2 * (uv + 0.5) / image_size - 1
    sampled = (
        F.grid_sample(
            field[:, None], coords[:, None], padding_mode="border", align_corners=False
        )
        .squeeze(1)
        .squeeze(1)
    )
    outside = F.relu(-uv) + F.relu(uv - (image_size - 1))
    return sampled.square().mean() + outside.square().sum(-1).mean()


def projection_outside_loss_pixels(points, k, image_size):
    """투영점이 영상 경계를 벗어난 거리의 제곱을 평균한다."""
    z = points[..., 2].clamp_min(1e-4)
    uv = points[..., :2] / z[..., None]
    uv = uv * torch.stack([k[0, 0], k[1, 1]]) + torch.stack([k[0, 2], k[1, 2]])
    outside = F.relu(-uv) + F.relu(uv - (image_size - 1))
    return outside.square().sum(-1).mean()


def temporal_component_energy(x, total_triplets, unit):
    """연속한 세 프레임의 이차 차분을 전체 영상의 유효 구간 수로 정규화한다."""
    if len(x) < 3:
        return x.sum() * 0
    acc = (x[2:] - 2 * x[1:-1] + x[:-2]) / unit
    # 프레임마다 상태 성분을 평균해 차원이 많은 변수가 시간 항을 과도하게 차지하지 않도록 한다.
    return acc.square().reshape(len(acc), -1).mean(-1).sum() / max(1, total_triplets)


def valid_batch_mass(valid, start, end):
    """전체 유효 관측에서 현재 배치가 차지하는 비율을 계산한다."""
    total = int(valid.sum())
    return float(valid[start:end].sum()) / total if total else 0.0


def project(vertices, k):
    uv = vertices[..., :2] / vertices[..., 2:].clamp_min(1e-4)
    return uv * torch.stack((k[0, 0], k[1, 1])) + torch.stack((k[0, 2], k[1, 2]))


def _triangle_distance(points, triangles):
    start = triangles
    edge = triangles.roll(-1, dims=-2) - start
    delta = points[..., None, :] - start
    fraction = (delta * edge).sum(-1) / edge.square().sum(-1).clamp_min(
        torch.finfo(points.dtype).eps
    )
    residual = delta - fraction.clamp(0, 1)[..., None] * edge
    distance = residual.square().sum(-1).amin(-1)
    cross = edge[..., 0] * delta[..., 1] - edge[..., 1] * delta[..., 0]
    a, b = (
        triangles[..., 1, :] - triangles[..., 0, :],
        triangles[..., 2, :] - triangles[..., 0, :],
    )
    area = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    inside = ((cross >= 0).all(-1) | (cross <= 0).all(-1)) & (
        area.abs() > torch.finfo(points.dtype).eps
    )
    return torch.where(inside, torch.zeros_like(distance), distance)


def distance_to_triangles_squared(points, triangles):
    """각 점→삼각형 합집합의 정확한 최근접 거리. 대응 선택은 chunk로 메모리를 제한한다."""
    selected = []
    # 2^20은 연산 임시 버퍼 한도다. 거리/대응/손실 정의 또는 최적화 설정을 바꾸지 않는다.
    chunk = max(1, (1 << 20) // max(1, len(triangles)))
    with torch.no_grad():
        for start in range(0, len(points), chunk):
            selected.append(
                _triangle_distance(
                    points[start : start + chunk, None, :], triangles[None]
                ).argmin(-1)
            )
    nearest = torch.cat(selected)
    return _triangle_distance(points, triangles[nearest])


def distance_to_mask_cells_squared(points, centers, cell_size):
    """관측 전경 pixel 셀 합집합까지의 거리. 셀 내부의 불필요한 중심 맞추기 힘은 없다."""
    selected = []
    chunk = max(1, (1 << 20) // max(1, len(centers)))
    with torch.no_grad():
        for start in range(0, len(points), chunk):
            outside = (
                points[start : start + chunk, None] - centers[None]
            ).abs() - cell_size / 2
            selected.append(outside.clamp_min(0).square().sum(-1).argmin(-1))
    outside = (points - centers[torch.cat(selected)]).abs() - cell_size / 2
    return outside.clamp_min(0).square().sum(-1)


def mask_centers(mask, image_size):
    size = torch.as_tensor(image_size, dtype=torch.float32, device=mask.device)
    grid_size = torch.tensor(
        (mask.shape[-1], mask.shape[-2]), dtype=torch.float32, device=mask.device
    )
    indices = mask.nonzero(as_tuple=False)
    return (indices[:, [1, 0]].to(torch.float32) + 0.5) * (
        size / grid_size
    ), size / grid_size


def footprint_loss(
    vertices,
    faces,
    raster,
    target,
    occluder,
    k,
    image_size,
    return_components=False,
    diagnostics=None,
):
    """고정 가시 면 대응에서 P→mask + mask→projected triangles의 프레임 평균.

    raster는 대응 선택용으로만 사용한다. hard raster의 정확한 전역 미분이라고 주장하지 않는다.
    각 step에서 현재 가시 면/최근접 대응을 다시 선택하고, 선택된 기하의 거리만 미분한다.
    """
    losses = []
    for frame in range(len(vertices)):
        observed = target[frame].bool() & ~occluder[frame].bool()
        if not observed.any():
            continue
        visible = (raster[frame, ..., 3] > 0) & ~occluder[frame].bool()
        face_ids = (
            torch.unique(raster[frame, ..., 3][visible].detach().to(torch.long)) - 1
        )
        uv = project(vertices[frame], k)
        target_centers, _ = mask_centers(observed, image_size)
        if not len(face_ids):
            # 손 마스크에 전부 가려진 경우와 화면 안에 예측 면 자체가 없는 경우를 구분한다.
            rendered = raster[frame, ..., 3] > 0
            face_ids = (
                torch.unique(raster[frame, ..., 3][rendered].detach().to(torch.long))
                - 1
            )
            if not len(face_ids):
                raise ValueError(
                    f"Observed foreground has no visible predicted mesh (batch frame {frame}; "
                    "no rasterized faces before hand occlusion). Check the initial pose and depth."
                )
            # 예측→관측은 평가 대상이 없다. 관측→물체의 자기 가시 면 거리는 미분 가능하다.
            forward = vertices[frame].sum() * 0
            if diagnostics is not None:
                diagnostics.append(
                    {
                        "frame": frame,
                        "reason": "prediction_fully_inside_hand_mask",
                        "rendered_pixels": int(rendered.sum()),
                        "observed_pixels": int(observed.sum()),
                    }
                )
        else:
            selected = faces[face_ids].to(torch.long)
            vertex_ids = torch.unique(selected)
            allowed = observed | occluder[frame].bool()
            allowed_centers, cell_size = mask_centers(allowed, image_size)
            forward = distance_to_mask_cells_squared(
                uv[vertex_ids], allowed_centers, cell_size
            ).mean()
        selected = faces[face_ids].to(torch.long)
        coverage = distance_to_triangles_squared(target_centers, uv[selected]).mean()
        losses.append(torch.stack((forward, coverage)))
    components = (
        torch.stack(losses).mean(0)
        if losses
        else torch.stack((vertices.sum() * 0, vertices.sum() * 0))
    )
    return components if return_components else components.sum()


def observation_coverage_loss(vertices, faces, raster, target, k, image_size):
    """관측된 손 픽셀 중심에서 손만 렌더했을 때 보이는 삼각형까지의 제곱 거리를 평균한다."""
    values = []
    for frame in range(len(vertices)):
        observed = target[frame].bool()
        if not observed.any():
            continue
        face_ids = (
            torch.unique(
                raster[frame, ..., 3][raster[frame, ..., 3] > 0].detach().long()
            )
            - 1
        )
        if not len(face_ids):
            raise ValueError(
                "Observed hand has no self-visible predicted mesh."
            )
        centers, _ = mask_centers(observed, image_size)
        triangles = project(vertices[frame], k)[faces[face_ids].long()]
        values.append(distance_to_triangles_squared(centers, triangles).mean())
    return torch.stack(values).mean() if values else vertices.sum() * 0


class SilhouetteRenderer:
    """손·물체 표면을 래스터화해 관측 마스크와의 일치도를 계산한다."""
    def __init__(self, device):
        import nvdiffrast.torch as dr

        if torch.device(device).type != "cuda":
            raise ValueError("Visible footprint optimization requires CUDA/nvdiffrast")
        self.dr = dr
        self.context = dr.RasterizeCudaContext(device=device)

    def rasterize(self, vertices, faces, k, image_size, resolution):
        # 면 선택은 이산 대응이다. subpixel triangle에 AA 위치 미분을 가정하지 않는다.
        with torch.no_grad():
            clip = camera_to_clip(vertices.detach(), k, image_size).contiguous()
            raster, _ = self.dr.rasterize(
                self.context, clip, faces, resolution=list(resolution), grad_db=False
            )
        return raster.flip(1)

    def surface_depth(self, vertices, faces, k, image_size, resolution):
        clip = camera_to_clip(vertices, k, image_size).contiguous()
        raster, _ = self.dr.rasterize(self.context, clip, faces, resolution=list(resolution), grad_db=False)
        depth, _ = self.dr.interpolate(vertices[..., 2:3].contiguous(), raster, faces)
        return depth[..., 0].flip(1), (raster[..., 3] > 0).flip(1)

    def order_statistics(self, hand, hand_faces, obj, object_faces, k, image_size, labels, sigma):
        resolution = labels.shape[-2:]
        zh, hand_hit = self.surface_depth(hand, hand_faces, k, image_size, resolution)
        zo, object_hit = self.surface_depth(obj, object_faces, k, image_size, resolution)
        valid = hand_hit & object_hit & (labels != 0)
        residual = F.relu(labels * (zh - zo)) / sigma
        counts = valid.sum((1, 2))
        return (residual.square() * valid).sum(), counts.sum(), (counts > 0).sum()

    def render(self, vertices, faces, k, image_size, resolution):
        return (
            self.rasterize(vertices, faces, k, image_size, resolution)[..., 3] > 0
        ).to(vertices.dtype)

    def loss(
        self,
        vertices,
        faces,
        k,
        image_size,
        target,
        occluder,
        return_components=False,
        diagnostics=None,
    ):
        raster = self.rasterize(vertices, faces, k, image_size, target.shape[-2:])
        return footprint_loss(
            vertices,
            faces,
            raster,
            target,
            occluder,
            k,
            image_size,
            return_components,
            diagnostics,
        )

    def coverage(self, vertices, faces, k, image_size, target):
        raster = self.rasterize(vertices, faces, k, image_size, target.shape[-2:])
        return observation_coverage_loss(vertices, faces, raster, target, k, image_size)


def rotation6d(x):
    """최적화 중인 6차원 회전 표현을 정규직교 행렬로 변환한다."""
    a = F.normalize(x[..., :3], dim=-1)
    b = F.normalize(x[..., 3:] - (a * x[..., 3:]).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], dim=-2)


def robust_squared(residual, sigma):
    """작은 잔차에는 제곱에 가까운 벌점을, 큰 잔차에는 선형에 가까운 벌점을 준다."""
    return (
        sigma * sigma * (torch.sqrt(1 + residual.square() / (sigma * sigma)) - 1)
    ).mean()


def surface_samples(mesh, count, seed):
    """면적 비례 샘플링. 같은 seed와 메시에서 같은 샘플을 생성한다."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(mesh.faces), count, p=mesh.area_faces / mesh.area)
    tri = mesh.triangles[idx]
    u = rng.random((count, 2))
    r = np.sqrt(u[:, :1])
    return (
        (1 - r) * tri[:, 0] + r * (1 - u[:, 1:]) * tri[:, 1] + r * u[:, 1:] * tri[:, 2]
    )


@wp.kernel
def _mesh_nearest_points(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    maximum: float,
    nearest: wp.array(dtype=wp.vec3),
    face_ids: wp.array(dtype=wp.int32),
    signs: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    result = wp.mesh_query_point_sign_winding_number(mesh, points[i], maximum)
    face_ids[i] = -1
    if result.result:
        nearest[i] = wp.mesh_eval_position(mesh, result.face, result.u, result.v)
        face_ids[i] = result.face
        signs[i] = -result.sign  # 이 파이프라인은 내부 양수, 외부 음수다.


class OriginalMeshDistance:
    """원본 고정 mesh의 GPU 최근접 거리. 선택만 detach하고 현재 query의 gradient를 유지한다."""

    def __init__(self, mesh, device):
        if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
            raise ValueError(
                "Mesh distance queries require a closed mesh with outward-facing, consistently wound faces"
            )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Mesh distance queries require CUDA")
        wp.init()
        self.vertices = torch.tensor(
            np.asarray(mesh.vertices), device=self.device, dtype=torch.float32
        )
        self.faces = torch.tensor(
            np.asarray(mesh.faces), device=self.device, dtype=torch.long
        )
        self.indices = self.faces.to(torch.int32).reshape(-1).contiguous()
        self.lo = self.vertices.amin(0)
        self.hi = self.vertices.amax(0)
        self.center = (self.lo + self.hi) / 2
        self.diagonal = float(torch.linalg.vector_norm(self.hi - self.lo))
        with wp.ScopedStream(wp.stream_from_torch(self.device)):
            self.bvh = wp.Mesh(
                wp.from_torch(self.vertices, dtype=wp.vec3),
                wp.from_torch(self.indices, dtype=wp.int32),
                support_winding_number=True,
            )

    def nearest_surface(self, points):
        """물체 좌표계의 질의점마다 최근접 삼각형 표면점과 거리 부호를 구한다."""
        shape = points.shape[:-1]
        query = points.detach().reshape(-1, 3).contiguous()
        if points.dtype != torch.float32 or points.device != self.vertices.device:
            raise ValueError("Mesh query points must be float32 coordinates on the same CUDA device")
        if not torch.isfinite(query).all():
            raise ValueError("Mesh query points contain nonfinite coordinates")
        if not len(query):
            return points.detach(), points[..., 0].detach() * 0
        nearest = torch.empty_like(query)
        face_ids = torch.empty(len(query), dtype=torch.int32, device=query.device)
        signs = torch.empty(len(query), dtype=torch.float32, device=query.device)
        maximum = (
            float(torch.linalg.vector_norm(query - self.center, dim=-1).amax())
            + self.diagonal
        )
        with wp.ScopedStream(wp.stream_from_torch(self.device)):
            wp.launch(
                _mesh_nearest_points,
                len(query),
                inputs=[
                    self.bvh.id,
                    wp.from_torch(query, dtype=wp.vec3),
                    maximum,
                    wp.from_torch(nearest, dtype=wp.vec3),
                    wp.from_torch(face_ids, dtype=wp.int32),
                    wp.from_torch(signs, dtype=wp.float32),
                ],
                device=str(self.vertices.device),
            )
        if (face_ids < 0).any():
            raise ValueError("Nearest-triangle query on the original mesh failed")
        return nearest.reshape_as(points), signs.reshape(shape)

    def __call__(self, points):
        nearest, signs = self.nearest_surface(points)
        return torch.linalg.vector_norm(points - nearest, dim=-1) * signs


def _sample_points(points, count, rng):
    """점 수가 부족하면 복원 추출하고, 빈 점 집합에는 무효 표시를 반환한다."""
    if not len(points):
        return np.zeros((count, 3), np.float32), False
    idx = rng.choice(len(points), count, replace=len(points) < count)
    return points[idx].astype(np.float32), True


def validate_scene_inputs(initial, k, count):
    """모델 간 배열 계약만 검사한다. 보정·보간·형 변환은 하지 않는다."""
    if count <= 0:
        raise ValueError("No input frames for postprocessing")
    shapes = {
        "pose": (count, 48),
        "hand_t": (count, 3),
        "betas": (10,),
        "object_R": (count, 3, 3),
        "object_t": (count, 3),
        "K": (3, 3),
    }
    for name, shape in shapes.items():
        value = np.asarray(k if name == "K" else initial[name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(
                f"Invalid postprocessing input {name}: expected finite values with shape {shape}, got {value.shape}"
            )
    rotations = np.asarray(initial["object_R"])
    if (
        not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-3)
        or (np.linalg.det(rotations) <= 0).any()
    ):
        raise ValueError("Postprocessing requires proper rotation matrices in object_R")


def load_hand_unknown_support(cache, frame, rgb_path, roles, manifest):
    """선택 손 후보 중 positive fit에 없는 영역은 background 증거로 쓰지 않는다."""
    from .common import sha256

    cache = Path(cache)
    folder = cache / "sam3"
    path = folder / "hand_crop" / f"{frame:06d}.png"
    if manifest.get("method") != "sam3_semantic_hand_crop_support":
        raise ValueError("Unexpected unobserved hand candidate protocol")
    record = manifest["frames"][str(frame)]
    if (
        sha256(rgb_path) != record["rgb_sha256"]
        or sha256(folder / "hand" / f"{frame:06d}.png") != record["raw_sha256"]
        or sha256(path) != record["crop_sha256"]
    ):
        raise ValueError(f"Unobserved hand candidate source mismatch at frame {frame}")
    with Image.open(path) as image:
        candidate = np.array(image) > 0
    if candidate.shape != roles.fit.shape or (roles.fit & ~candidate).any():
        raise ValueError("The hand candidate mask must contain the fit mask and have the same resolution")
    return candidate & ~roles.fit


def prepare_observations(cache, frames, k, cfg, seed):
    """공동 정합에 쓰는 물체 앞면 깊이, 마스크 거리장, 가림 순서와 접촉 관측을 준비한다."""
    from pathlib import Path

    cache = Path(cache)
    manifest_path = cache / "sam3/hand_crop.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Missing unobserved hand candidates. Run the sam3 stage first"
        )
    candidate_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fields, mask_valid, silhouettes, occluders = [], [], [], []
    order_labels = []
    boundary = []
    front_depth = []
    size_px = 2 * cfg["order_erosion_px"] + 1
    order_kernel = np.ones((size_px, size_px), np.uint8)
    contact_gate = []
    width = 2 * cfg["contact"]["mask_dilation_radius_px"] + 1
    kernel = np.ones((width, width), np.uint8)
    w, h = Image.open(frames[0]).size
    resize = min(1.0, cfg["observation_long_side"] / max(w, h))
    size = (max(2, round(w * resize)), max(2, round(h * resize)))
    # 관측 격자마다 원본 픽셀 하나를 선택해 렌더 깊이와 관측 깊이를 같은 위치에서 읽는다.
    xs = np.floor((np.arange(size[0]) + 0.5) * w / size[0]).astype(int)
    ys = np.floor((np.arange(size[1]) + 0.5) * h / size[1]).astype(int)
    for t, frame in enumerate(frames):
        with Image.open(frame) as image:
            if image.size != (w, h):
                raise ValueError("Frame resolution changes within the video")
        with np.load(cache / "moge" / f"{t:06d}.npz") as d:
            depth, depth_valid = d["depth"], d["valid"]
        hand_masks = load_hand_mask_roles(cache, t)
        hand_unknown = load_hand_unknown_support(
            cache, t, frame, hand_masks, candidate_manifest
        )
        obj = np.asarray(Image.open(cache / "sam3" / "object" / f"{t:06d}.png")) > 0
        if (
            depth.shape != (h, w)
            or depth_valid.shape != (h, w)
            or hand_masks.raw.shape != (h, w)
            or obj.shape != (h, w)
        ):
            raise ValueError(f"Observation resolution mismatch: {frame}")
        if depth_valid.dtype != np.bool_:
            raise ValueError(f"MoGe valid must be a boolean mask: {frame}")
        if not np.isfinite(depth[depth_valid]).all() or (depth[depth_valid] <= 0).any():
            raise ValueError(
                f"MoGe contains invalid depths in its valid region: {frame}"
            )
        hand_visible = cv2.erode((hand_masks.fit & ~obj).astype(np.uint8), order_kernel)
        obj_visible = cv2.erode((obj & ~hand_masks.occluder).astype(np.uint8), order_kernel)
        depth_support = obj_visible.astype(bool) & depth_valid
        front_depth.append(np.where(depth_support, depth, 0)[np.ix_(ys, xs)])
        labels = hand_visible.astype(np.int8) - obj_visible.astype(np.int8)
        order_labels.append(cv2.resize(labels.astype(np.float32), size, interpolation=cv2.INTER_NEAREST_EXACT))
        # 물체 마스크 바깥 3픽셀 이내의 손 맞춤 마스크 픽셀을 경계 관측으로 쓴다.
        boundary.append(np.packbits(hand_masks.fit & ~obj & (distance_transform_edt(~obj)<=3),axis=1))
        dilated_hand = cv2.dilate(hand_masks.fit.astype(np.uint8), kernel) > 0
        contact_gate.append((dilated_hand & obj).any())
        frame_fields, frame_mask_valid = [], []
        frame_silhouettes, frame_occluders = [], []
        for target_index, (target, occluder) in enumerate(
            [(obj, hand_masks.occluder), (hand_masks.fit, obj)]
        ):
            # 반대 대상이 가리는 영역은 투영점에 벌점을 주지 않는다.
            allowed_mask = target | occluder
            if target_index == 1:
                # 미관측 영역은 손이 없다는 근거에서만 제외한다. 손이 보이거나 다른 대상을 가린다는 근거로 사용하지 않는다.
                allowed_mask = allowed_mask | hand_unknown
            allowed = np.asarray(
                Image.fromarray(allowed_mask).resize(size, Image.Resampling.NEAREST)
            )

            field = pixel_distance_field(allowed, (w, h))
            if not target.any():
                field[:] = 0
            frame_fields.append(field)
            visible = np.asarray(
                Image.fromarray(target & ~occluder).resize(
                    size, Image.Resampling.NEAREST
                )
            )
            if target_index == 1 and (target & ~occluder).any() and not visible.any():
                raise ValueError(
                    f"Visible hand observation disappeared during resizing: {frame}"
                )
            hidden = np.asarray(
                Image.fromarray(occluder).resize(size, Image.Resampling.NEAREST)
            )
            frame_silhouettes.append(visible)
            frame_occluders.append(hidden)
            frame_mask_valid.append(
                bool((visible & ~hidden).any())
                if target_index == 0
                else bool(target.any())
            )
        fields.append(frame_fields)
        mask_valid.append(frame_mask_valid)
        silhouettes.append(frame_silhouettes)
        occluders.append(frame_occluders)
    result = {
        "boundary": np.asarray(boundary),
        "front_depth": np.asarray(front_depth),
        "depth_x": xs, "depth_y": ys,
        "order_labels": np.asarray(order_labels),
        "contact_gate": np.asarray(contact_gate),
        "fields": np.asarray(fields),
        "image_size": np.array([w, h]),
    }
    result["mask_valid"] = np.asarray(mask_valid)
    result["silhouettes"] = np.asarray(silhouettes)
    result["occluders"] = np.asarray(occluders)
    return result


def visible_parts(vertices, hand_faces, weights, obj_vertices, obj_faces, band, k):
    """관측 경계의 광선에서 가장 먼저 보이는 손 부위별 픽셀 수를 센다."""
    import open3d as o
    # 경계 띠의 픽셀에서 광선을 쏴 가장 앞에 보이는 손 부위를 센다.
    y,x=np.nonzero(band)
    if not len(x):
        return np.zeros(6,dtype=int)
    rays=np.stack([0*x,0*x,0*x,(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones_like(x)],axis=1)
    scene=o.t.geometry.RaycastingScene(nthreads=2)
    for mesh,faces in [(vertices,hand_faces),(obj_vertices,obj_faces)]:
        scene.add_triangles(o.core.Tensor(mesh.astype('float32')),o.core.Tensor(faces.astype('uint32')))
    hit=scene.cast_rays(o.core.Tensor(rays.astype('float32')),nthreads=2)
    ok=hit['geometry_ids'].numpy()==0
    face=hit['primitive_ids'].numpy()[ok]
    uv=hit['primitive_uvs'].numpy()[ok]
    bary=np.column_stack([1-uv.sum(1),uv])
    labels=(weights[hand_faces[face]]*bary[:,:,None]).sum(1).argmax(1)
    return np.bincount(labels,minlength=6)


def optimize(initial, mesh, observations, k, mano, cfg, device, seed=302):
    """손가락 자세, MANO 형상 β, 물체 배율을 고정하고 프레임별 손목과 물체의 회전·이동을 맞춘다.

    rigid 단계는 물체 앞면 깊이와 손·물체 실루엣, 관통, 초기 자세와의 차이, 시간 평활 등을 사용한다.
    rigid가 끝나면 접촉 대응을 정하고 Adam을 초기화한다. joint 단계에서 접촉과 가림 순서 항을 더한다.
    물체 깊이는 영상 전체 유효 픽셀로, 가림 순서는 유효 픽셀 평균에 활성 프레임 비율을 곱해 정규화한다.
    마스크는 유효 프레임 단위로, 접촉 항은 활성 패드 또는 활성 프레임 단위로 평균한다.
    """
    torch.manual_seed(seed)
    to = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    pose0, ht0, ot0 = map(to, [initial["pose"], initial["hand_t"], initial["object_t"]])
    hr0 = to(
        Rotation.from_rotvec(initial["pose"].reshape(-1, 3))
        .as_matrix()
        .reshape(-1, 16, 3, 3)
    )
    or0 = to(initial["object_R"])
    ht = torch.nn.Parameter(ht0.clone())
    ot = torch.nn.Parameter(ot0.clone())
    hr = torch.nn.Parameter(to(encode_rot6d(hr0.cpu().numpy())))
    obr = torch.nn.Parameter(to(encode_rot6d(initial["object_R"])))
    beta0 = to(initial["betas"])
    surface = to(surface_samples(mesh, cfg["surface_points"], seed))
    mesh_distance = OriginalMeshDistance(mesh, device)
    obs = {key: to(value) for key, value in observations.items() if key != "boundary"}
    renderer = SilhouetteRenderer(device)
    depth_k = to(k).clone()
    # 깊이 비교는 정수 좌표가 MoGe 픽셀 중심이다. 실루엣 경로의 K와 반 픽셀 차이가 난다.
    depth_k[:2, 2] += 0.5
    depth_x, depth_y = obs["depth_x"].long(), obs["depth_y"].long()
    native_size = tuple(int(x) for x in observations["image_size"])
    object_vertices = to(np.asarray(mesh.vertices))
    object_faces = torch.as_tensor(
        np.asarray(mesh.faces, dtype=np.int32), device=device
    )
    hand_faces = torch.as_tensor(np.asarray(mano.faces, dtype=np.int32), device=device)
    coverage_valid = observations["silhouettes"][:, 1].any(axis=(-1, -2))
    k = to(k)
    f = len(pose0)
    history = []
    sigma = cfg["robust_distance_m"]
    scales = cfg["scales"]
    w = cfg["weights"]
    contact = cfg["contact"]
    groups = [torch.as_tensor(g, device=device) for g in
              contact_vertex_groups(mano, contact["thumb_tip_vertex"])]

    # 최적화 중에는 회전행렬을 직접 전달해 축각 변환의 0·π 경계를 피하고, 내보낼 때 MANO를 다시 계산한다.
    def hand_forward(mats, translation):
        return mano(
            global_orient=mats[:, :1],
            hand_pose=mats[:, 1:],
            betas=beta0[None].expand(len(mats), -1),
            transl=translation,
        )

    for stage in cfg["stages"]:
        joint = stage["name"] == "joint"
        if joint:
            with torch.no_grad():
                ids_list, near_list, eligible_list, counts = [], [], [], []
                weights = mano.lbs_weights.cpu().numpy()
                parts = np.column_stack([weights[:,0]]+[weights[:,j:j+3].sum(1) for j in (1,4,7,10,13)])

                for start in range(0, f, cfg["batch_frames"]):
                    idx = slice(start, min(f, start + cfg["batch_frames"]))
                    rotations = torch.cat((rotation6d(hr[idx])[:, :1], hr0[idx, 1:]), dim=1)
                    vertices = hand_forward(rotations, ht[idx]).vertices
                    signed = mesh_distance((vertices - ot[idx, None]) @ rotation6d(obr[idx]))
                    ids = torch.stack([g[signed[:, g].abs().argmin(1)] for g in groups], 1)
                    gap = signed.gather(1, ids)
                    exterior = gap <= 0
                    limit = (-gap).masked_fill(~exterior, torch.inf).amin(1, keepdim=True)
                    limit = limit.clamp_min(contact["activation_distance_m"])
                    # 후보 거리 한계에 attraction_sigma_m만큼 여유를 둔다.
                    candidates = exterior & (-gap <= limit+contact["attraction_sigma_m"])
                    candidates[:,0] = False
                    eligible_list.append(candidates)
                    for n in range(len(vertices)):
                        frame = start+n
                        if observations["contact_gate"][frame]:
                            obj = object_vertices @ rotation6d(obr[frame]).T + ot[frame]
                            mask = np.unpackbits(observations["boundary"][frame],axis=1,count=native_size[0])
                            counts.append(visible_parts(vertices[n].cpu().numpy(),mano.faces,parts,obj.cpu().numpy(),
                                mesh.faces,mask,k.cpu().numpy()))
                        else:
                            counts.append(np.zeros(6,dtype=int))
                    ids_list.append(ids)
                    near_list.append(obs["contact_gate"][idx].bool()[:, None] & exterior & (-gap <= limit))
                pad_ids, near = torch.cat(ids_list), torch.cat(near_list)
                original = near.clone()
                eligible = torch.cat(eligible_list)
                evidence = torch.as_tensor(np.asarray(counts),device=device)
                votes = evidence.masked_fill(~eligible,0)
                winners = (votes == votes.amax(1,keepdim=True)) & (votes>0)
                persistent = torch.zeros_like(winners)
                persistent[1:] |= winners[:-1]
                persistent[:-1] |= winners[1:]
                # 현재 프레임에서 최다이고 직전 또는 직후 프레임에서도 최다인 부위를 추가한다. 동률도 허용한다.
                if cfg.get("boundary_contact",True):
                    near |= persistent & winners & obs["contact_gate"].bool()[:,None]
                selection = dict(before=original.tolist(),after=near.tolist(),pixels=evidence.tolist(),ids=pad_ids.tolist())
                active = near.any(1)
                pad_count = max(int(near.sum()), 1)
                active_count = max(int(active.sum()), 1)
                print(f"Contact: {int(active.sum())}/{f} frames, {int(near.sum())} pads", flush=True)
        # 손가락 자세와 물체 배율은 고정하고 각 단계가 시작될 때 Adam 상태를 초기화한다.
        optimizer = torch.optim.Adam([ht, ot, hr, obr], lr=cfg["learning_rate"])
        for iteration in range(stage["iterations"]):
            optimizer.zero_grad(set_to_none=True)
            totals = {}
            # 물체 앞면 깊이의 직접 기울기는 물체의 이동과 회전에만 누적한다.
            depth_params = (ot, obr)
            depth_grads = [torch.zeros_like(param) for param in depth_params]
            depth_sum = 0.0
            depth_count = 0
            if joint:
                # 가림 항은 배치별 분자의 기울기를 모은 다음 영상 전체의 유효 픽셀 수로 정규화한다.
                pose_params = (ht, ot, hr, obr)
                order_grads = [torch.zeros_like(param) for param in pose_params]
                order_pixels = order_frames = 0
                order_energy = 0.0
            mask_breakdown = {
                "to_observation_px2": 0.0,
                "coverage_px2": 0.0,
                "outside_px2": 0.0,
            }
            visibility_fallback_frames = []
            hand_coverage_total = 0.0
            for start in range(0, f, cfg["batch_frames"]):
                end = min(f, start + cfg["batch_frames"])
                # 다음 두 프레임까지 읽어 배치 경계에서도 이차 차분을 계산한다.
                halo_end = min(f, end + 2)
                idx = slice(start, end)
                rh_all = rotation6d(hr[start:halo_end])
                rh_all = torch.cat([rh_all[:, :1], hr0[start:halo_end, 1:]], dim=1)
                ro_all = rotation6d(obr[start:halo_end])
                hand = hand_forward(rh_all[: end - start], ht[idx]).vertices
                obj = surface[None] @ ro_all[: end - start].transpose(
                    -1, -2
                ) + ot[idx, None]
                object_full = object_vertices[None] @ ro_all[
                    : end - start
                ].transpose(-1, -2) + ot[idx, None]
                terms = {}
                masses = {"temporal": 1.0}
                if joint:
                    numerator, pixels, active_frames = renderer.order_statistics(
                        hand, hand_faces, object_full, object_faces, k, obs["image_size"],
                        obs["order_labels"][idx], cfg["order_sigma_m"])
                    gradients = torch.autograd.grad(numerator, pose_params, retain_graph=True)
                    for accumulator, gradient in zip(order_grads, gradients):
                        accumulator.add_(gradient)
                    order_energy += numerator.item()
                    order_pixels += pixels.item()
                    order_frames += active_frames.item()
                for target, points, name in [(0, obj, "object"), (1, hand, "hand")]:
                    if target == 0:
                        # 원본 해상도에서 관측 픽셀에 해당하는 래스터 값만 골라 물체 앞면의 깊이를 보간한다.
                        clip = camera_to_clip(object_full, depth_k, native_size).contiguous()
                        raster, _ = renderer.dr.rasterize(renderer.context, clip, object_faces,
                            resolution=list(native_size[::-1]), grad_db=False)
                        # 영상의 행은 위에서, 래스터의 행은 아래에서 시작하므로 y 인덱스를 뒤집는다.
                        compact = raster[:, native_size[1]-1-depth_y[:, None], depth_x[None, :]].contiguous()
                        rendered, _ = renderer.dr.interpolate(object_full[..., 2:3].contiguous(),
                                                               compact, object_faces)
                        observed = obs["front_depth"][idx]
                        valid = (observed > 0) & (compact[..., 3] > 0)
                        count = int(valid.sum())
                        if count:
                            residual = rendered[..., 0][valid] - observed[valid]
                            numerator = robust_squared(residual, sigma) * count / sigma**2
                            grads = torch.autograd.grad(numerator, depth_params, retain_graph=True)
                            for accumulator, gradient in zip(depth_grads, grads):
                                accumulator.add_(gradient)
                            depth_sum += numerator.item()
                            depth_count += count
                    mask_good = obs["mask_valid"][idx, target].bool()
                    if mask_good.any():
                        if target == 0:
                            visibility = []
                            forward, coverage = renderer.loss(
                                object_full[mask_good],
                                object_faces,
                                k,
                                obs["image_size"],
                                obs["silhouettes"][idx, target][mask_good],
                                obs["occluders"][idx, target][mask_good],
                                return_components=True,
                                diagnostics=visibility,
                            )
                            frame_ids = (
                                np.flatnonzero(observations["mask_valid"][idx, target])
                                + start
                            )
                            visibility_fallback_frames.extend(
                                int(frame_ids[item["frame"]]) for item in visibility
                            )
                            outside = projection_outside_loss_pixels(
                                points[mask_good], k, obs["image_size"]
                            )
                            terms[name + "_mask"] = forward + coverage + outside
                            mass = valid_batch_mass(
                                observations["mask_valid"][:, target], start, end
                            )
                            for key, value in zip(
                                mask_breakdown, (forward, coverage, outside)
                            ):
                                mask_breakdown[key] += float(value.detach()) * mass
                        else:
                            terms[name + "_mask"] = projection_loss_pixels(
                                points[mask_good],
                                k,
                                obs["fields"][idx, target][mask_good],
                                obs["image_size"],
                            )
                    else:
                        terms[name + "_mask"] = points.sum() * 0
                    masses[name + "_mask"] = valid_batch_mass(
                        observations["mask_valid"][:, target], start, end
                    )
                coverage_good = torch.as_tensor(coverage_valid[idx], device=device)
                hand_coverage = (
                    renderer.coverage(
                        hand[coverage_good],
                        hand_faces,
                        k,
                        obs["image_size"],
                        obs["silhouettes"][idx, 1][coverage_good],
                    )
                    if coverage_good.any()
                    else hand.sum() * 0
                )
                coverage_mass = valid_batch_mass(coverage_valid, start, end)
                hand_coverage_total += float(hand_coverage.detach()) * coverage_mass
                # 손 정점을 카메라 좌표계에서 물체 좌표계로 옮겨 배율이 적용된 메시까지의 거리를 구한다.
                local_hand = ((hand - ot[idx, None]) @ ro_all[: end - start])
                signed = mesh_distance(local_hand)
                penetration = F.relu(
                    signed - cfg["penetration_margin_m"]
                )
                terms["penetration"] = (penetration / sigma).square().mean()
                if joint:
                    gaps = signed.gather(1, pad_ids[idx])
                    terms["contact_attraction"] = (
                        (gaps / contact["attraction_sigma_m"]).square() * near[idx]
                    ).sum() / pad_count
                    excess = F.relu(signed - contact["penetration_margin_m"])
                    top = (excess / contact["penetration_sigma_m"]).square().topk(
                        contact["penetration_vertex_count"], dim=1
                    ).values.mean(1)
                    terms["contact_penetration"] = (top * active[idx]).sum() / active_count
                    masses.update(contact_attraction=1.0, contact_penetration=1.0)
                terms["translation_prior"] = (
                    (ht[idx] - ht0[idx]) / scales["translation_prior_m"]
                ).square().mean() + ((ot[idx] - ot0[idx]) / scales["translation_prior_m"]).square().mean()
                terms["rotation_prior"] = (
                    (ro_all[: end - start] - or0[idx]).square().mean()
                )
                terms["pose_prior"] = (rh_all[: end - start] - hr0[idx]).square().mean()
                temporal = hand.sum() * 0
                if halo_end - start >= 3:
                    for x, unit in [
                        (ht[start:halo_end], scales["temporal_translation_m"]),
                        (ot[start:halo_end], scales["temporal_translation_m"]),
                        (rh_all, scales["temporal_rotation_matrix"]),
                        (ro_all, scales["temporal_rotation_matrix"]),
                    ]:
                        temporal = temporal + temporal_component_energy(x, f - 2, unit)
                terms["temporal"] = temporal
                terms["positive_depth"] = (
                    F.relu(scales["minimum_depth_m"] - hand[..., 2]).square().mean()
                    + F.relu(scales["minimum_depth_m"] - obj[..., 2]).square().mean()
                ) / sigma**2
                fraction = (end - start) / f
                # temporal은 이미 전체 프레임 수로 정규화했으므로 다시 배치 비율을 곱하지 않는다.
                loss = sum(
                    w[name] * value * masses.get(name, fraction)
                    for name, value in terms.items()
                )
                loss = loss + w["hand_mask"] * hand_coverage * coverage_mass
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Nonfinite optimization loss: {stage['name']} / {iteration}"
                    )
                loss.backward()
                for key, value in terms.items():
                    totals[key] = totals.get(key, 0.0) + float(
                        value.detach()
                    ) * masses.get(key, fraction)
            if joint:
                mass = order_frames / (f * max(order_pixels, 1))
                for param, gradient in zip(pose_params, order_grads):
                    param.grad.add_(gradient, alpha=w["front_order"] * mass)
                totals["front_order"] = order_energy * mass
            totals["object_depth"] = depth_sum / max(depth_count, 1)
            for param, gradient in zip(depth_params, depth_grads):
                param.grad.add_(gradient, alpha=w["object_depth"] / max(depth_count, 1))
            torch.nn.utils.clip_grad_norm_([ht, ot, hr, obr], 10.0)
            optimizer.step()
            with torch.no_grad():
                # rot6d를 매 step 정규직교화해 퇴화와 파라미터 norm 발산을 막는다.
                hr.copy_(rotation6d(hr)[..., :2, :].reshape_as(hr))
                obr.copy_(rotation6d(obr)[..., :2, :].reshape_as(obr))
                hr[:, 1:] = to(encode_rot6d(hr0.cpu().numpy()))[:, 1:]
            if (
                iteration == 0
                or (iteration + 1) % 20 == 0
                or iteration + 1 == stage["iterations"]
            ):
                history.append(
                    {
                        "stage": stage["name"],
                        "iteration": iteration + 1,
                        **totals,
                        "object_depth_pixels": depth_count,
                        **({"order_pixels": order_pixels, "order_active_frames": order_frames} if joint else {}),
                        "hand_mask": totals["hand_mask"] + hand_coverage_total,
                        "hand_mask_components": {
                            "forward_px2": totals["hand_mask"],
                            "coverage_px2": hand_coverage_total,
                        },
                        "object_mask_components": mask_breakdown,
                        "object_mask_visibility_fallback_frames": visibility_fallback_frames,
                    }
                )
                print(
                    f"{stage['name']} {iteration + 1}/{stage['iterations']} loss={sum(w[n] * v for n, v in totals.items()) + w['hand_mask'] * hand_coverage_total:.5f}",
                    flush=True,
                )
                if visibility_fallback_frames:
                    print(
                        f"Object projection fully inside hand mask: coverage-only term for "
                        f"{len(visibility_fallback_frames)} frames; first={visibility_fallback_frames[:8]}",
                        flush=True,
                    )
    rh_final = rotation6d(hr).detach().cpu().numpy()
    pose = Rotation.from_matrix(rh_final.reshape(-1, 3, 3)).as_rotvec().reshape(f, 48)
    state = {
        "pose": pose,
        "hand_t": ht.detach().cpu().numpy(),
        "betas": beta0.cpu().numpy(),
        "object_R": rotation6d(obr).detach().cpu().numpy(),
        "object_t": ot.detach().cpu().numpy(),
    }
    history[-1]["boundary_selection"] = selection
    return state, mesh, history


def _absolute(root, value):
    value = Path(value).expanduser()
    return value if value.is_absolute() else root / value


def fit_scale(cache, initial, mesh, k, cfg, device, seed):
    """추적이 지지되고 손 가림이 없는 프레임에서 관측점과 메시 표면의 거리 및 실루엣으로 공통 배율을 추정한다.

    배율 적합은 관측점의 최근접 메시 표면을 사용하고, 이후 공동 정합은 같은 픽셀의 앞면 깊이를 사용한다.
    """
    # 가림 검사는 영상 너비 640px 기준 5px 팽창, 깊이점 30개·10프레임 이상, 최대 600회.
    # 120회 이후 최근 40회 배율의 상대 범위가 0.001 이하면 수렴한다.
    with np.load(cache / "foundationpose/object.npz") as state:
        supported = state["tracking_supported"]
    frames, clouds, masks = [], [], []
    rng = np.random.default_rng(seed)
    with Image.open(cache / "sam3/object/000000.png") as image:
        width, height = image.size
    radius = max(1, round(5 * width / 640))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    resize = min(1, cfg["observation_long_side"] / max(width, height))
    size = (max(2, round(width * resize)), max(2, round(height * resize)))
    for frame in np.flatnonzero(supported):
        name = f"{frame:06d}.png"
        with Image.open(cache / "sam3/object" / name) as image:
            obj = np.asarray(image) > 0
        with Image.open(cache / "sam3/hand" / name) as image:
            hand = np.asarray(image, dtype=np.uint8)
        if np.any(obj & (cv2.dilate(hand, kernel) > 0)):
            continue
        with np.load(cache / "moge" / f"{frame:06d}.npz") as data:
            cloud = backproject(data["depth"], k, obj & data["valid"])
        if len(cloud) < 30:
            continue
        frames.append(int(frame))
        clouds.append(_sample_points(cloud, cfg["observation_points"], rng)[0])
        masks.append(np.asarray(Image.fromarray(obj).resize(size, Image.Resampling.NEAREST)))
    report = {"frames": frames, "radius_px": radius, "history": [], "scale": 1.0}
    if len(frames) < 10:
        report["reason"] = "insufficient_frames"
        return report

    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)

    target = tensor(masks, torch.bool)
    occluder = torch.zeros_like(target)
    cloud = tensor(clouds)
    vertices = tensor(mesh.vertices)
    mesh_distance = OriginalMeshDistance(mesh, device)
    faces = tensor(mesh.faces, torch.int32)
    intrinsic = tensor(k)
    r0 = tensor(initial["object_R"][frames])
    t0 = tensor(initial["object_t"][frames])
    r = torch.nn.Parameter(tensor(encode_rot6d(initial["object_R"][frames])))
    t = torch.nn.Parameter(t0.clone())
    log_scale = torch.nn.Parameter(tensor(0.0))
    params = [r, t, log_scale]
    adam = torch.optim.Adam(params, lr=cfg["learning_rate"])
    renderer = SilhouetteRenderer(device)
    sigma = cfg["robust_distance_m"]
    weights = cfg["weights"]
    bound = np.log(cfg["max_scale_ratio"])
    recent_scale = []
    for step in range(1, 601):
        adam.zero_grad(set_to_none=True)
        totals = np.zeros(4)
        for start in range(0, len(frames), cfg["batch_frames"]):
            batch = slice(start, min(start + cfg["batch_frames"], len(frames)))
            fraction = (batch.stop - batch.start) / len(frames)
            scale = log_scale.exp()
            rotation = rotation6d(r[batch])
            transpose = rotation.transpose(-1, -2)
            translation = t[batch, None]
            local_cloud = ((cloud[batch] - translation) @ rotation) / scale
            distance = mesh_distance(local_cloud).abs() * scale
            world = (vertices * scale) @ transpose + translation
            depth = robust_squared(distance, sigma) / sigma**2
            silhouette = renderer.loss(world, faces, intrinsic, (width, height), target[batch], occluder[batch])
            translation_prior = ((t[batch] - t0[batch]) / cfg["scales"]["translation_prior_m"]).square().mean()
            rotation_prior = (rotation - r0[batch]).square().mean()
            terms = [depth, silhouette, translation_prior, rotation_prior]
            weight_names = ["object_depth", "object_mask", "translation_prior", "rotation_prior"]
            loss = sum(weights[key] * term for key, term in zip(weight_names, terms))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite scale fit at step {step}")
            (fraction * loss).backward()
            totals += fraction * np.asarray([float(term.detach()) for term in terms])
        (weights["scale_prior"] * log_scale.square()).backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
        adam.step()
        with torch.no_grad():
            log_scale.clamp_(-bound, bound)
            r.copy_(rotation6d(r)[..., :2, :].reshape_as(r))
        recent_scale.append(float(log_scale.detach().exp()))
        converged = step >= 120 and max(recent_scale[-40:]) / min(recent_scale[-40:]) - 1 <= 0.001
        if converged or step == 1 or step % 20 == 0:
            scale_value = float(log_scale.detach().exp())
            report["history"].append({
                "step": step, "scale": scale_value, "pre_step_terms": totals.tolist(),
                "mean_delta_z_mm": float((t[:, 2] - t0[:, 2]).mean().detach()) * 1000,
            })
            print(f"Object scale fit {step}/600 scale={scale_value:.6f}", flush=True)
        if converged:
            break
    report["converged"] = converged
    report["scale"] = report["history"][-1]["scale"]
    return report


def apply_scale(cache, initial, mesh, k, cfg, device, seed):
    """추정한 배율을 메시 복사본에 적용하고 적합 과정을 캐시에 기록한다."""
    report = fit_scale(cache, initial, mesh, k, cfg, device, seed)
    output = cache / "postprocess"
    output.mkdir(parents=True, exist_ok=True)
    (output / "object_scale_fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    scaled_mesh = mesh.copy()
    scaled_mesh.vertices *= report["scale"]
    return scaled_mesh


def contact_vertex_groups(model, thumb_tip_vertex):
    """오른손 MANO의 손바닥과 다섯 손가락에서 안쪽을 향한 정점을 찾는다."""
    template = model.v_template.detach().cpu().numpy()
    rest = model.J_regressor.detach().cpu().numpy() @ template
    normals = trimesh.Trimesh(template, model.faces, process=False).vertex_normals
    palm = np.cross(rest[1] - rest[0], rest[7] - rest[0])
    weights = model.lbs_weights.detach().cpu().numpy()
    parts = np.column_stack([weights[:, 0]] + [weights[:, j:j+3].sum(1) for j in (1,4,7,10,13)]).argmax(1)
    groups = []
    for part in range(6):
        direction = rest[1] - template[thumb_tip_vertex] if part == 5 else palm
        groups.append(np.flatnonzero((parts == part) & (normals @ direction > 0)))
    return groups


def run(ctx):

    """고정 손 형상과 손가락 자세에서 접촉을 포함해 공동 정합하고 반환 상태를 내보낸다."""
    root, cache = Path(ctx["root"]), Path(ctx["cache"])
    cfg = ctx["config"]
    opt = cfg["optimization"]
    device = cfg["device"]
    with np.load(cache / "haptic/hand.npz") as data:
        initial = {key: data[key].copy() for key in ("pose", "hand_t", "betas")}
    with np.load(cache / "foundationpose/object.npz") as data:
        initial.update({key: data[key].copy() for key in ("object_R", "object_t")})
    mesh = trimesh.load(cache / "sam3d/object.glb", force="mesh")
    k = np.load(cache / "moge/K.npy")
    mesh = apply_scale(cache, initial, mesh, k, opt, device, cfg["seed"])
    frames = frame_paths(ctx["frames"])
    validate_scene_inputs(initial, k, len(frames))
    mano_dir = _absolute(root, cfg["paths"]["mano"])
    model = make_mano(mano_dir, device)
    output = cache / "postprocess/visible_footprint"
    output.mkdir(parents=True, exist_ok=True)
    (output / "context.json").write_text(json.dumps(ctx, indent=2), encoding="utf-8")
    for name in ("postprocess.provenance.json", "postprocess.runtime.json"):
        if (cache / name).is_file():
            shutil.copy2(cache / name, output / name)
    np.savez_compressed(output / "initial_state.npz", **initial)
    results = _absolute(root, cfg["paths"]["results"])
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError(
            "Collision distance requires a watertight, consistently wound mesh"
        )
    observations = prepare_observations(cache, frames, k, opt, cfg["seed"])

    state, final_mesh, history = optimize(
        initial,
        mesh,
        observations,
        k,
        make_mano(mano_dir, device, rotations=True),
        opt,
        device,
        cfg["seed"],
    )
    path = export_result(results, ctx["video_id"], state, final_mesh, k, model)
    validate(path, mano_dir, len(frames))
    (output / "loss_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Validated direct export: {path}", flush=True)
