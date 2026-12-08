"""HaPTIC crop 추론과 PnP 기반 MANO 카메라 연결."""

from pathlib import Path
import json
import os
import sys

from scipy.spatial.transform import Rotation
import cv2
import numpy as np
import torch
import yaml

from .common import (
    interpolate,
    resolve,
    model_setup,
    shared_model,
    _numpy,
    make_mano,
)


def crop_sequence(cache, frames):
    """추적 대상과 겹치는 교집합 전 semantic 손을 crop에만 쓴다. 관측 마스크는 수정하지 않는다."""
    from .common import sha256

    cache = Path(cache)
    folder = cache / "sam3"
    manifest = json.loads((folder / "hand_crop.json").read_text(encoding="utf-8"))
    if manifest.get("method") != "sam3_semantic_hand_crop_support":
        raise ValueError("Unexpected HaPTIC crop support protocol")
    centers = []
    sizes = []
    crop_valid = []
    raw_valid = []
    from PIL import Image

    for t, path in enumerate(frames):
        mask_path = folder / "hand_crop" / f"{t:06d}.png"
        raw_path = folder / "hand" / f"{t:06d}.png"
        record = manifest["frames"][str(t)]
        if (
            sha256(path) != record["rgb_sha256"]
            or sha256(raw_path) != record["raw_sha256"]
            or sha256(mask_path) != record["crop_sha256"]
        ):
            raise ValueError(f"HaPTIC crop support source mismatch at frame {t}")
        with Image.open(mask_path) as image:
            mask = np.array(image) > 0
        with Image.open(raw_path) as image:
            raw = np.array(image) > 0
        if mask.shape != raw.shape:
            raise ValueError("Crop support resolution mismatch")
        y, x = np.nonzero(mask)
        ok = len(x) >= 4
        crop_valid.append(ok)
        raw_valid.append(raw.sum() >= 4)
        centers.append(
            [(x.min() + x.max()) / 2, (y.min() + y.max()) / 2] if ok else [0, 0]
        )
        sizes.append([max(2, np.ptp(x)), max(2, np.ptp(y))] if ok else [0, 0])
    return (
        interpolate(np.asarray(centers), crop_valid),
        interpolate(np.asarray(sizes), crop_valid),
        np.asarray(raw_valid),
        np.asarray(crop_valid),
    )


def clip_crop_sequence(seq, indices):
    """모델 clip의 최대 bbox 변을 공유해 프레임별 crop 축척을 맞춘다."""
    local = {"img_dir": seq["img_dir"], "imgname": [seq["imgname"][i] for i in indices]}
    for key in ("center", "scale", "focal", "is_right", "cTw", "hand_pose", "hand_tsl"):
        local[key] = np.asarray(seq[key])[indices].copy()
    local["scale"][:] = local["scale"].max()
    return local


class HandCropClips:
    """원본 Seq2Clip의 RGB 전처리/clip 순서는 유지하고 실제 crop 크기를 clip에서 공유한다."""

    def __init__(self, cfg, seq, n, overlap, box_mode):
        from haptic.datasets.seq2clip import Seq2Clip

        self.cls = Seq2Clip
        self.cfg = cfg
        self.seq = seq
        self.n = n
        self.overlap = overlap
        self.box_mode = box_mode
        self.base = Seq2Clip(
            cfg, seq, n, overlap=overlap, box_mode=box_mode, load_depth=False
        )
        self.index_list = self.base.index_list
        self.rescale_factor = self.base.rescale_factor

    def __len__(self):
        return len(self.index_list)

    def __getitem__(self, index):
        seq = clip_crop_sequence(self.seq, self.index_list[index])
        local = self.cls(
            self.cfg,
            seq,
            self.n,
            overlap=self.overlap,
            box_mode=self.box_mode,
            load_depth=False,
        )
        batch = local[0]
        batch["crop_source_scale"] = seq["scale"].copy()
        return batch


def project(points, k):
    projected = np.asarray(points) @ np.asarray(k).T
    return projected[..., :2] / projected[..., 2:3]


def crop_targets(vertices, pred_cam, center, crop_side, focal, image_size):
    """원본 HAPTIC의 crop perspective와 원본 crop affine의 역변환."""
    z = 2 * focal / (image_size * pred_cam[:, 0] + 1e-9)
    camera = np.column_stack([pred_cam[:, 1:], z])
    points = vertices + camera[:, None]
    if (points[..., 2] <= 0).any():
        raise ValueError("Raw HaPTIC crop camera contains points behind camera")
    uv_crop = focal * points[..., :2] / points[..., 2:3] + image_size / 2
    return (uv_crop - image_size / 2) * crop_side[:, None, None] / image_size + center[
        :, None
    ]


def solve_rigid_camera(vertices, targets, k):
    """SQPnP 후보를 양의 깊이로 검사하고 LM으로 동일 재투영 목적을 정밀화한다."""
    xyz = np.ascontiguousarray(vertices, dtype=np.float64)
    uv = np.ascontiguousarray(targets, dtype=np.float64)
    k = np.ascontiguousarray(k, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or uv.shape != (len(xyz), 2) or len(xyz) < 6:
        raise ValueError("Camera fitting needs corresponding Nx3/Nx2 arrays, N>=6")
    if (
        not all(np.isfinite(a).all() for a in (xyz, uv, k))
        or k[0, 0] <= 0
        or k[1, 1] <= 0
    ):
        raise ValueError("Non-finite camera inputs or invalid focal length")
    result = cv2.solvePnPGeneric(xyz, uv, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not result[0]:
        raise RuntimeError("SQPnP failed")
    candidates = []
    for rvec, tvec in zip(result[1], result[2]):
        rvec, tvec = cv2.solvePnPRefineLM(
            xyz,
            uv,
            k,
            None,
            rvec.copy(),
            tvec.copy(),
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-10),
        )
        q = cv2.Rodrigues(rvec)[0]
        t = tvec.reshape(3)
        transformed = xyz @ q.T + t
        if not np.isfinite(transformed).all() or (transformed[:, 2] <= 0).any():
            continue
        error = float(
            np.sqrt(np.mean(np.sum((project(transformed, k) - uv) ** 2, axis=-1)))
        )
        candidates.append((error, q, t))
    if not candidates:
        raise RuntimeError("No positive-depth calibrated hand pose")
    error, q, t = min(candidates, key=lambda item: item[0])
    return q, t, error


def compose_mano_camera(global_rotation, root_joint, correction, translation):
    """MANO의 root-joint 회전 pivot을 보존해 Q*X+t를 MANO R/transl로 표현한다."""
    new_rotation = correction @ global_rotation
    new_translation = translation + (correction - np.eye(3)) @ root_joint
    return new_rotation, new_translation


def read_selected_raw(folder, count):
    """겹치는 클립에서 선택한 행을 원본 프레임 번호에 맞춰 모은다."""
    selected, coverage = {}, np.zeros(count, int)
    for path in sorted(folder.glob("clip_*.npz")):
        with np.load(path) as data:
            indices = data["frame_indices"]
            for row in data["selected_rows"]:
                frame = int(indices[row])
                if not 0 <= frame < count:
                    raise ValueError(f"Raw frame out of range: {frame}")
                coverage[frame] += 1
                for key in (
                    "pred_cam",
                    "rotations",
                    "betas",
                    "local_vertices",
                    "box_center",
                    "source_seq_scale",
                    "intrinsics",
                ):
                    selected.setdefault(key, [None] * count)[frame] = data[key][
                        row
                    ].copy()
                selected.setdefault("rescale_factor", [None] * count)[frame] = float(
                    data["crop_rescale_factor"]
                )
    if not (coverage == 1).all():
        raise ValueError(
            f"Raw data must cover every frame exactly once: {coverage.tolist()}"
        )
    return {key: np.asarray(value) for key, value in selected.items()}


def calibrate_cached_hand(ctx):
    """저장한 클립 관측과 손 형상으로 PnP를 풀어 MANO를 카메라 좌표에 맞춘다."""
    root, cache = Path(ctx["root"]), Path(ctx["cache"])
    output = cache / "haptic"
    with np.load(output / "uncalibrated_hand.npz") as data:
        source = {key: data[key].copy() for key in data.files}
    count = len(source["pose"])
    raw = read_selected_raw(output / "connections", count)
    k = np.load(cache / "moge/K.npy")
    if not np.allclose(raw["intrinsics"], k[None], atol=1e-5):
        raise ValueError("Raw HaPTIC intrinsics and current scene K differ")
    config_path = Path(ctx["config"]["models"]["haptic"]["model_config"])
    config = yaml.safe_load(
        (config_path if config_path.is_absolute() else root / config_path).read_text(
            encoding="utf-8"
        )
    )
    crop_side = raw["source_seq_scale"].max(-1) / 2 * raw["rescale_factor"] * 200
    targets = crop_targets(
        raw["local_vertices"],
        raw["pred_cam"],
        raw["box_center"],
        crop_side,
        config["EXTRA"]["FOCAL_LENGTH"],
        config["MODEL"]["IMAGE_SIZE"],
    )
    device = ctx["config"]["device"]
    mano_path = Path(ctx["config"]["paths"]["mano"])
    model = make_mano(
        mano_path if mano_path.is_absolute() else root / mano_path,
        device,
        rotations=True,
    )
    matrices = (
        Rotation.from_rotvec(source["pose"].reshape(-1, 3))
        .as_matrix()
        .reshape(count, 16, 3, 3)
    )
    if not np.allclose(matrices, raw["rotations"], atol=1e-5):
        raise ValueError("Uncalibrated MANO rotations do not match selected raw rows")
    local_vertices, roots = [], []
    with torch.inference_mode():
        for start in range(0, count, 32):
            end = min(start + 32, count)
            r = torch.tensor(matrices[start:end], dtype=torch.float32, device=device)
            beta = torch.tensor(source["betas"], dtype=torch.float32, device=device)[
                None
            ].expand(end - start, -1)
            hand = model(global_orient=r[:, :1], hand_pose=r[:, 1:], betas=beta)
            local_vertices.append(hand.vertices.cpu().numpy())
            roots.append(hand.joints[:, 0].cpu().numpy())
    local_vertices, roots = np.concatenate(local_vertices), np.concatenate(roots)
    corrected, hand_t, corrections, translations, errors = (
        matrices.copy(),
        [],
        [],
        [],
        [],
    )
    for frame in range(count):
        q, t, error = solve_rigid_camera(local_vertices[frame], targets[frame], k)
        corrected[frame, 0], translation = compose_mano_camera(
            matrices[frame, 0], roots[frame], q, t
        )
        hand_t.append(translation)
        corrections.append(q)
        translations.append(t)
        errors.append(error)
        if frame == 0 or (frame + 1) % 30 == 0 or frame + 1 == count:
            print(
                f"Camera {frame+1}/{count}: reprojection RMS={error:.3f}px", flush=True
            )
    hand_t, corrections, translations = map(
        np.asarray, (hand_t, corrections, translations)
    )
    pose = (
        Rotation.from_matrix(corrected.reshape(-1, 3, 3)).as_rotvec().reshape(count, 48)
    )
    # 손목을 중심으로 합성한 변환이 MANO 계층에서 같은 정점을 생성하는지 확인한다.
    max_error = 0.0
    with torch.inference_mode():
        for start in range(0, count, 32):
            end = min(start + 32, count)
            r = torch.tensor(corrected[start:end], dtype=torch.float32, device=device)
            hand = model(
                global_orient=r[:, :1],
                hand_pose=r[:, 1:],
                betas=torch.tensor(source["betas"], dtype=torch.float32, device=device)[
                    None
                ].expand(end - start, -1),
                transl=torch.tensor(
                    hand_t[start:end], dtype=torch.float32, device=device
                ),
            )
            expected = (
                local_vertices[start:end] @ corrections[start:end].transpose(0, 2, 1)
                + translations[start:end, None]
            )
            max_error = max(
                max_error, float(np.abs(hand.vertices.cpu().numpy() - expected).max())
            )
    if max_error > 1e-5:
        raise ValueError(f"Camera/MANO root-pivot composition mismatch: {max_error}m")
    np.savez_compressed(
        output / "hand.npz",
        pose=pose,
        hand_t=hand_t,
        betas=source["betas"],
        valid=source["valid"],
    )
    np.savez_compressed(
        output / "camera.npz",
        target_uv=targets,
        correction_R=corrections,
        correction_t=translations,
        root_joint=roots,
        reprojection_rms_px=errors,
    )
    report = {
        "method": "SQPnP + LM; fixed MANO articulation/betas and scene K",
        "target": "HaPTIC native crop projection mapped by actual per-frame crop affine",
        "frames": count,
        "mean_reprojection_rms_px": float(np.mean(errors)),
        "max_reprojection_rms_px": float(np.max(errors)),
        "mano_composition_max_error_m": max_error,
        "relative_depth_policy": "translation estimated by PnP from native crop correspondences",
        "warning": "Model-predicted 2D correspondences and estimated K; not GT calibrated pose or guaranteed metric accuracy.",
    }
    (output / "camera.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def unique_clip_rows(indices, written):
    """이미 채택한 overlap/마지막 반복 패딩은 실제 프레임에 다시 쓰지 않는다."""
    seen = set(np.flatnonzero(written).tolist())
    rows = []
    for row, index in enumerate(indices):
        if not 0 <= index < len(written):
            raise ValueError(f"HaPTIC frame index out of range: {index}")
        if index not in seen:
            rows.append(row)
            seen.add(index)
    return rows


def run(ctx):
    """손 영역을 클립 단위로 추론하고 프레임별 카메라 정합 결과를 저장한다."""
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from .common import frame_paths

    spec, repo, cache = model_setup(ctx, "haptic")
    # 원본 renderer.py는 미지정 시 EGL을 선택한다. Windows는 native WGL을 쓴다.
    # init_renderer=False여도 utils import에서 pyrender/OpenGL이 로드된다.
    if sys.platform == "win32":
        os.environ["PYOPENGL_PLATFORM"] = "win32"
    import haptic.models.haptic as module

    device = ctx["config"]["device"]

    def load_model():
        cfg = OmegaConf.load(resolve(ctx, spec["model_config"]))
        # 학습 당시 개인 절대 경로만 실행 머신 경로로 교체한다.
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
        cfg.MANO.MODEL_PATH = str(resolve(ctx, ctx["config"]["paths"]["mano"]))
        cfg.MANO.MEAN_PARAMS = str(resolve(ctx, spec["mean_params"]))
        model = getattr(module, cfg.MODEL.get("TARGET", "HAPTIC"))(
            cfg, init_renderer=False
        )
        checkpoint = torch.load(
            resolve(ctx, spec["checkpoint"]), map_location="cpu", weights_only=False
        )
        missing, unexpected = model.load_state_dict(
            checkpoint["state_dict"], strict=False
        )
        trainable = dict(model.named_parameters())
        bad = [key for key in missing if key in trainable]
        if bad:
            raise ValueError(f"Missing trained weights in the HaPTIC checkpoint: {bad}")
        return model.to(device).eval(), cfg, missing, unexpected

    model, saved_cfg, missing, unexpected = shared_model(ctx, "haptic", load_model)
    cfg = OmegaConf.create(OmegaConf.to_container(saved_cfg, resolve=False))
    frames = frame_paths(ctx["frames"])
    f = len(frames)
    k = np.load(cache / "moge" / "K.npy")
    centers, sizes, valid, crop_valid = crop_sequence(cache, frames)
    seq = {
        "img_dir": ctx["frames"],
        "imgname": [p.name for p in frames],
        "center": centers,
        "scale": sizes / 100 * spec["bbox_padding"],
        "focal": np.tile(k, (f, 1, 1))[:, None],
        "is_right": np.ones(f, dtype=int),
        "cTw": np.tile(np.eye(4), (f, 1, 1)),
        "hand_pose": np.zeros((f, 45)),
        "hand_tsl": np.zeros((f, 3)),
    }
    n = cfg.MODEL.NUM_FRAMES
    overlap = 1 if n > 1 else 0
    dataset = HandCropClips(cfg, seq, n, overlap=overlap, box_mode=spec["box_mode"])
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    rotations = np.zeros((f, 16, 3, 3))
    betas = np.zeros((f, 10))
    written = np.zeros(f, dtype=bool)
    diagnostic_dir = cache / "haptic" / "connections"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    for previous_clip in diagnostic_dir.glob("clip_*.npz"):
        previous_clip.unlink()
    with torch.inference_mode():
        for b, batch in enumerate(loader):
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            pred = model(batch)
            camera = _numpy(pred["pred_cam"])
            indices = dataset.index_list[b]
            rows = unique_clip_rows(indices, written)
            box_size = _numpy(batch["box_size"][0])
            box_center = _numpy(batch["box_center"][0])
            params = pred["pred_mano_params"]
            r = np.concatenate(
                [
                    _numpy(params["global_orient"]).reshape(-1, 1, 3, 3),
                    _numpy(params["hand_pose"]).reshape(-1, 15, 3, 3),
                ],
                axis=1,
            )
            np.savez_compressed(
                diagnostic_dir / f"clip_{b:04d}.npz",
                frame_indices=np.asarray(indices),
                selected_rows=np.asarray(rows, dtype=np.int64),
                pred_cam=camera,
                rotations=r,
                betas=_numpy(params["betas"]).reshape(-1, 10),
                local_vertices=_numpy(pred["pred_vertices"]).reshape(-1, 778, 3),
                box_center=box_center,
                box_size=box_size,
                source_bbox_size=sizes[indices],
                source_seq_scale=_numpy(batch["crop_source_scale"][0]),
                crop_support_valid=crop_valid[indices],
                raw_mask_valid=valid[indices],
                crop_rescale_factor=np.asarray(dataset.rescale_factor),
                intrinsics=_numpy(batch["intr"][0]),
                image_size=_numpy(batch["img_size"][0]),
            )
            for j in rows:
                idx = indices[j]
                rotations[idx] = r[j]
                betas[idx] = _numpy(params["betas"]).reshape(-1, 10)[j]
                written[idx] = True
    if not written.all():
        raise ValueError(
            f"HaPTIC actual frames were not written: {np.flatnonzero(~written).tolist()}"
        )
    pose = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(f, 48)
    betas = np.median(betas[np.asarray(valid)], axis=0)
    if not all(np.isfinite(x).all() for x in [pose, betas]):
        raise ValueError("HaPTIC output contains nonfinite values")
    output = cache / "haptic"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "uncalibrated_hand.npz",
        pose=pose,
        betas=betas,
        valid=np.asarray(valid),
    )
    (output / "checkpoint_keys.json").write_text(
        json.dumps({"missing": missing, "unexpected": unexpected}), encoding="utf-8"
    )
    (output / "connections.json").write_text(
        json.dumps(
            {
                "method": "raw_crop_camera",
                "camera_conversion": "official HaPTIC renderer functions",
                "actual_frames_written": int(written.sum()),
                "frames": f,
                "padding_policy": "keep first prediction per real frame; do not overwrite with padding",
                "diagnostics": str(diagnostic_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    calibrate_cached_hand(ctx)
