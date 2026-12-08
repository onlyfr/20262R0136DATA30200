"""점 프롬프트에서 손·물체 마스크를 영상에 전파하고 프레임별 손 관측 영역을 저장한다."""

from PIL import Image
import hashlib
import json
from pathlib import Path
import numpy as np

from . import common
from .common import resolve, model_setup, shared_model, _numpy


def select_hand_fit(raw, masks):
    """원래 대상과 IoU가 가장 큰 의미상 손 하나를 고른다. 새 픽셀은 추가하지 않는다."""
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 3 or masks.shape[1:] != raw.shape:
        raise ValueError("SAM3 semantic mask resolution does not match the raw mask")
    if not len(masks):
        return np.zeros_like(raw), None
    intersection = (masks & raw).sum(axis=(1, 2))
    union = (masks | raw).sum(axis=(1, 2))
    iou = np.divide(intersection, union, out=np.zeros(len(masks)), where=union > 0)
    selected = int(np.argmax(iou))
    if intersection[selected] == 0:
        return np.zeros_like(raw), None
    return raw & masks[selected], selected


def refine_hand_observations(ctx, predictor, crop_only=False):
    """같은 SAM3 detector의 프레임별 RGB 의미 관측으로 후처리용 손 영역을 만든다."""
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from .common import frame_paths

    processor = Sam3Processor(predictor.model.detector, device=ctx["config"]["device"])
    folder = Path(ctx["cache"]) / "sam3"
    output = folder / "hand_fit"
    if not crop_only:
        output.mkdir(parents=True, exist_ok=True)
    crop_output = folder / "hand_crop"
    crop_output.mkdir(parents=True, exist_ok=True)
    from .common import sha256

    crop_report = {
        "method": "sam3_semantic_hand_crop_support",
        "text_prompt": "hand",
        "confidence_threshold": processor.confidence_threshold,
        "resolution": processor.resolution,
        "selection": "same maximum raw/semantic instance IoU; selected semantic before intersection",
        "checkpoint_sha256": sha256(
            resolve(ctx, ctx["config"]["models"]["sam3"]["checkpoint"])
        ),
        "producer_sha256": sha256(Path(__file__)),
        "frames": {},
    }
    report = {
        "method": "sam3_semantic_hand_intersection",
        "text_prompt": "hand",
        "confidence_threshold": processor.confidence_threshold,
        "resolution": processor.resolution,
        "selection": "maximum raw/semantic instance IoU; positive overlap required; no raw fallback",
        "crop_source": "separate selected semantic hand before intersection",
        "frames": {},
    }
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for t, path in enumerate(frame_paths(ctx["frames"])):
            raw_path = folder / "hand" / f"{t:06d}.png"
            with Image.open(raw_path) as image:
                raw = np.array(image) > 0
            with Image.open(path) as image:
                state = processor.set_text_prompt(
                    "hand", processor.set_image(image.convert("RGB"))
                )
            masks = _numpy(state["masks"])[:, 0] > 0
            fit, selected = select_hand_fit(raw, masks)
            crop = masks[selected] if selected is not None else np.zeros_like(raw)
            crop_path = crop_output / f"{t:06d}.png"
            Image.fromarray(crop.astype(np.uint8) * 255).save(crop_path)
            crop_report["frames"][str(t)] = {
                "rgb_sha256": sha256(path),
                "raw_sha256": sha256(raw_path),
                "crop_sha256": sha256(crop_path),
                "selected_instance": selected,
                "missing": selected is None,
                "score": (
                    float(state["scores"][selected]) if selected is not None else None
                ),
            }
            fit_path = output / f"{t:06d}.png"
            if not crop_only:
                Image.fromarray(fit.astype(np.uint8) * 255).save(fit_path)
            report["frames"][str(t)] = {
                "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "fit_sha256": hashlib.sha256(fit_path.read_bytes()).hexdigest(),
                "rgb_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "raw_pixels": int(raw.sum()),
                "fit_pixels": int(fit.sum()),
                "semantic_instances": len(masks),
                "selected_instance": selected,
                "selected_score": (
                    float(state["scores"][selected]) if selected is not None else None
                ),
                "missing": selected is None,
            }
            del state
            if t % 50 == 0:
                print(
                    f"{ctx['video_id']} hand fit {t + 1}: raw={raw.sum()} fit={fit.sum()}",
                    flush=True,
                )
    # 마지막에만 완료 계약을 교체한다. 중도 실패 시 이전 계약과의 hash 불일치로 실패한다.
    for name, value in [("hand_crop.json", crop_report)] + (
        [] if crop_only else [("hand_fit.json", report)]
    ):
        manifest = folder / name
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
        temporary.replace(manifest)


def run(ctx):
    """프롬프트에서 손·물체 마스크를 추적하고 손 정합과 잘라내기에 쓸 마스크를 저장한다."""
    import torch
    from .common import frame_paths

    spec, repo, cache = model_setup(ctx, "sam3")
    from sam3.model_builder import build_sam3_video_predictor

    frames = frame_paths(ctx["frames"])
    w, h = Image.open(frames[0]).size
    prompts = ctx["prompts"]
    predictor = shared_model(
        ctx,
        "sam3",
        lambda: build_sam3_video_predictor(
            checkpoint_path=str(resolve(ctx, spec["checkpoint"])),
            gpus_to_use=[0],
            compile=False,
        ),
        close=lambda model: model.shutdown(),
    )
    output = cache / "sam3"
    session_id = None
    try:
        for target in ["hand", "object"]:
            folder = output / target
            folder.mkdir(parents=True, exist_ok=True)
            session_id = predictor.handle_request(
                {"type": "start_session", "resource_path": ctx["frames"]}
            )["session_id"]
            for prompt in prompts[target]:
                pts = np.asarray(prompt["points"], dtype=np.float32) / [w, h]
                predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": prompt["frame"],
                        "obj_id": 1,
                        "points": torch.tensor(pts, dtype=torch.float32),
                        "point_labels": torch.tensor(
                            prompt["labels"], dtype=torch.int32
                        ),
                    }
                )
            seen = set()
            for response in predictor.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "both",
                    "start_frame_index": min(p["frame"] for p in prompts[target]),
                }
            ):
                t = response["frame_index"]
                out = response["outputs"]
                ids = _numpy(out["out_obj_ids"]).reshape(-1)
                masks = _numpy(out["out_binary_masks"])
                match = np.flatnonzero(ids == 1)
                mask = (
                    masks[match[0]].squeeze() if len(match) else np.zeros((h, w), bool)
                )
                if mask.shape != (h, w):
                    raise ValueError("SAM3 mask resolution does not match the original frame")
                Image.fromarray((mask > 0).astype(np.uint8) * 255).save(
                    folder / f"{t:06d}.png"
                )
                seen.add(t)
            if seen != set(range(len(frames))):
                raise ValueError(
                    f"SAM3 propagation missed frames: {set(range(len(frames))) - seen}"
                )
            predictor.handle_request(
                {"type": "close_session", "session_id": session_id}
            )
            session_id = None
        refine_hand_observations(ctx, predictor)
    finally:
        if session_id:
            predictor.handle_request(
                {"type": "close_session", "session_id": session_id}
            )
        if common.MODEL_POOL is None:
            predictor.shutdown()
