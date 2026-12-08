"""프레임별 깊이와 카메라 내부 파라미터를 추정하고 배경 깊이를 기준으로 프레임 간 배율을 맞춘다."""

from PIL import Image
import numpy as np

from .common import fixed_intrinsics, resolve, model_setup, shared_model, _numpy


def normalize_background(ctx, raw_folder=None):
    """고정 카메라의 정적 왼쪽 배경으로 시간 배율을 맞춘다. 오른쪽은 검증용이다.

    원본은 raw/에 보존하며 항상 원본에서 계산하므로 반복 실행해도 중복 보정하지 않는다.
    시간 중앙값은 상대 기준이며 절대 metric 정답을 제공하지 않는다.
    """
    import json
    from pathlib import Path
    from .common import frame_paths, load_hand_mask_roles
    from .common import sha256

    output = Path(ctx["cache"]) / "moge"
    raw = Path(raw_folder) if raw_folder is not None else output / "raw"
    frames = frame_paths(ctx["frames"])
    depths, grays, exclusions, validity = [], [], [], []
    for t, frame in enumerate(frames):
        with np.load(raw / f"{t:06d}.npz") as data:
            depth, valid = data["depth"], data["valid"]
            valid = valid & np.isfinite(depth) & (depth > 0)
            depths.append(depth[::4, ::4].copy())
            validity.append(valid[::4, ::4].copy())
        obj = (
            np.asarray(Image.open(Path(ctx["cache"]) / f"sam3/object/{t:06d}.png")) > 0
        )
        hand = load_hand_mask_roles(Path(ctx["cache"]), t).occluder
        exclusions.append((obj | hand)[::4, ::4])
        rgb = np.asarray(Image.open(frame).convert("RGB"))[::4, ::4].astype(np.float32)
        grays.append(rgb.mean(-1))
    depths = np.stack(depths)
    deviation = np.stack(grays).std(0)
    allowed = ~np.any(exclusions, axis=0) & np.all(validity, axis=0)
    if not allowed.any():
        raise ValueError("No shared valid pixels for static-background depth normalization")
    stable = allowed & (deviation <= np.median(deviation[allowed]))
    left = stable.copy()
    left[:, left.shape[1] // 2 :] = False
    right = stable & ~left
    if not left.any():
        raise ValueError("Insufficient left-side background for depth normalization")
    reference = np.median(depths, axis=0)
    left_scale = np.median(depths[:, left] / reference[left], axis=1)
    right_scale = (
        np.median(depths[:, right] / reference[right], axis=1)
        if right.any()
        else np.empty(0, dtype=depths.dtype)
    )
    scale = left_scale / np.median(left_scale)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid depth normalization scale")
    records = []
    for t, factor in enumerate(scale):
        path = raw / f"{t:06d}.npz"
        target = output / path.name
        if path.resolve() == target.resolve():
            raise ValueError("Raw and normalized depth directories must differ")
        with np.load(path) as data:
            depth, valid = data["depth"], data["valid"]
            normalized = (depth / float(factor)).astype(np.float32)
        np.savez_compressed(target, depth=normalized, valid=valid)
        records.append(
            {
                "frame": t,
                "scale": float(factor),
                "raw_sha256": sha256(path),
                "normalized_sha256": sha256(target),
            }
        )
    np.savez_compressed(
        output / "normalization.npz",
        scale=scale,
        left_scale=left_scale,
        right_scale=right_scale,
        stable_mask=stable,
    )
    (output / "normalization.json").write_text(
        json.dumps(
            {
                "method": "static_left_background_temporal_median_v1",
                "gauge": "median(left_scale)=1; absolute metric scale remains unverified",
                "raw_folder": str(raw.resolve()),
                "frames": records,
                "heldout_right_available": bool(right.any()),
                "heldout_right_log_std_before": (
                    float(np.std(np.log(right_scale))) if right.any() else None
                ),
                "heldout_right_log_std_after": (
                    float(np.std(np.log(right_scale / scale))) if right.any() else None
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return scale


def run(ctx):
    """프레임별 깊이와 내부행렬을 추정하고 영상 단위로 정규화한 관측을 저장한다."""
    import torch
    from .common import frame_paths

    spec, repo, cache = model_setup(ctx, "moge")
    from moge.model.v3 import MoGeModel

    model = shared_model(
        ctx,
        "moge",
        lambda: (
            MoGeModel.from_pretrained(str(resolve(ctx, spec["checkpoint"])))
            .to(ctx["config"]["device"])
            .eval()
        ),
    )
    output = cache / "moge"
    output.mkdir(parents=True, exist_ok=True)
    raw_output = output / "raw"
    raw_output.mkdir(parents=True, exist_ok=True)
    intrinsics = []
    with torch.inference_mode():
        for t, frame in enumerate(frame_paths(ctx["frames"])):
            rgb = np.asarray(Image.open(frame).convert("RGB"))
            h, w = rgb.shape[:2]
            image = torch.tensor(
                rgb / 255.0, dtype=torch.float32, device=ctx["config"]["device"]
            ).permute(2, 0, 1)
            pred = model.infer(image, refine_steps=spec["refine_steps"])
            depth = _numpy(pred["depth"]).astype(np.float32)
            valid = _numpy(pred["mask"]).astype(bool) & np.isfinite(depth) & (depth > 0)
            k = _numpy(pred["intrinsics"]).copy()
            # MoGe가 반환한 정규화 내부행렬을 원본 영상의 픽셀 좌표계로 변환한다.
            k[0] *= w
            k[1] *= h
            intrinsics.append(k)
            np.savez_compressed(
                raw_output / f"{t:06d}.npz",
                depth=np.where(valid, depth, 0),
                valid=valid,
            )
            print(f"MoGe {t + 1}", flush=True)
    np.save(output / "K.npy", fixed_intrinsics(intrinsics))
    np.save(output / "K_per_frame.npy", np.asarray(intrinsics))
    normalize_background(ctx)
