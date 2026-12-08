"""FoundationPose로 물체 자세를 등록·추적하고 관측과 어긋나면 재등록 후보를 비교한다."""

from pathlib import Path
from types import SimpleNamespace
import logging
import json
import random
import sys
import tempfile

from PIL import Image
import numpy as np

from .common import interpolate, load_hand_mask_roles, model_setup, shared_model, _numpy


def valid_pose(pose):
    """카메라 앞에 놓인 유한한 강체 변환인지 검사한다. 영상과의 일치도는 별도로 평가한다."""
    pose = np.asarray(pose)
    return bool(
        pose.shape == (4, 4)
        and np.isfinite(pose).all()
        and pose[2, 3] > 0
        and np.allclose(pose[3], [0, 0, 0, 1])
        and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)
        and np.linalg.det(pose[:3, :3]) > 0
    )


def registration_candidates(est, reference=None):
    """정제된 후보를 모델의 점수 순서대로 기록한다. 점수는 같은 등록 호출 안에서 비교한다.

    모델 내부 자세는 중심을 옮긴 메시 기준이다. 기록할 때는 원본 메시에서 카메라로
    가는 변환으로 환산한다. 후보나 점수가 없으면 빈 목록과 사유를 반환한다.
    """
    poses, scores = getattr(est, "poses", None), getattr(est, "scores", None)
    if poses is None or scores is None:
        return {"status": "unavailable", "candidates": []}
    poses = _numpy(poses).copy()
    scores = _numpy(scores).reshape(-1).copy()
    if poses.shape != (len(scores), 4, 4):
        return {"status": "invalid_shape", "candidates": []}
    transform = _numpy(est.get_tf_to_centered_mesh()).copy()
    rows = []
    for rank, (pose, score) in enumerate(zip(poses, scores)):
        original = pose @ transform
        good = valid_pose(original)
        row = {
            "rank": rank,
            "score": float(score) if np.isfinite(score) else None,
            "pose_original_mesh_to_camera": original.tolist() if np.isfinite(original).all() else None,
            "valid": good,
            "tracked_rotation_delta_deg": None,
            "tracked_translation_delta_m": None,
        }
        if good and reference is not None and valid_pose(reference):
            cosine = (np.trace(original[:3, :3] @ reference[:3, :3].T) - 1) / 2
            row["tracked_rotation_delta_deg"] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
            row["tracked_translation_delta_m"] = float(np.linalg.norm(original[:3, 3] - reference[:3, 3]))
        rows.append(row)
    return {"status": "recorded", "coordinate_system": "original input mesh to camera",
            "scope": "all refined candidates in estimator rank order; scores are within-registration batch",
            "candidates": rows}



def continuous_registration_rank(log, reference, symmetries, max_degrees=45.0):
    """네 방향 중 하나에서 현재 추적 자세와 각도 조건을 만족하는 최고 점수 후보를 찾는다.

    대칭 회전은 후보의 자격을 판정할 때만 적용한다. 반환값은 모델이 정제한 원래
    후보의 순위이며, 프레임 사이의 방향 선택은 정방향 추적이 끝난 뒤 수행한다.
    """
    rows = log.get("candidates", [])
    for row in rows:
        row["symmetry_reduced_tracked_rotation_delta_deg"] = None
        row["eligibility_branch"] = None
        if not row.get("valid") or not valid_pose(reference):
            continue
        rotation = np.asarray(row["pose_original_mesh_to_camera"])[:3, :3]
        relative = (rotation[None] @ symmetries) @ reference[:3, :3].T
        angle = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1)-1)/2, -1, 1)))
        row["symmetry_reduced_tracked_rotation_delta_deg"] = float(angle.min())
        row["eligibility_branch"] = int(np.argmin(angle))
    eligible = [row for row in rows
                if row.get("valid") and row.get("score") is not None
                and np.isfinite(row["score"])
                and row.get("symmetry_reduced_tracked_rotation_delta_deg") is not None
                and np.isfinite(row["symmetry_reduced_tracked_rotation_delta_deg"])
                and row["symmetry_reduced_tracked_rotation_delta_deg"] <= max_degrees]
    best = max(eligible, key=lambda row: (row["score"], -row["rank"])) if eligible else None
    top = rows[0] if rows else None
    return (None if best is None else int(best["rank"])), {
        "mode": "highest_score_within_four_branch_tracked_rotation_bound",
        "reference": "current_frame_tracked_pose",
        "eligibility_only_candidate_pose_not_transformed": True,
        "max_degrees": max_degrees, "eligible_candidates": len(eligible),
        "selected_rank_zero_based": None if best is None else int(best["rank"]),
        "score_gap_from_unrestricted_top":
            float(top["score"]-best["score"]) if best is not None and top and top.get("score") is not None else None,
        "reason": "no_eligible_candidate_keep_track" if best is None else "bounded_candidate",
    }


def add_previous_frame_deltas(log, previous):
    """현재 프레임의 추적 자세와 비교한 값에 더해 직전 프레임으로부터의 회전·이동량도 기록한다."""
    for row in log["candidates"]:
        row["previous_frame_rotation_delta_deg"] = None
        row["previous_frame_translation_delta_m"] = None
        if previous is None or not valid_pose(previous) or not row["valid"]:
            continue
        pose = np.asarray(row["pose_original_mesh_to_camera"])
        cosine = (np.trace(pose[:3, :3] @ previous[:3, :3].T) - 1) / 2
        row["previous_frame_rotation_delta_deg"] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        row["previous_frame_translation_delta_m"] = float(np.linalg.norm(pose[:3, 3] - previous[:3, 3]))


def tracking_evidence(
    render_depth, depth, raw_mask, occluder, previous_mask, minimum_pixels
):
    """상호 불일치의 다수결과 관측 보류 사유. 새 조정용 수치 문턱은 두지 않는다.

    마스크의 의미적 정답을 보장하지 않는다. 손 가림은 보수적으로 미관측 처리한다.
    minimum_pixels는 기존 FoundationPose 설정을 그대로 사용한다.
    """
    from scipy.ndimage import label

    rendered = render_depth > 0
    target = raw_mask & ~occluder
    predicted = rendered & ~occluder
    supported_depth = target & np.isfinite(depth) & (depth > 0)
    common = target & predicted
    intersection = int(common.sum())
    observed_count, predicted_count = int(target.sum()), int(predicted.sum())
    union = int((target | predicted).sum())
    components, count = label(target)
    sizes = np.bincount(components.ravel())[1:]
    largest = int(sizes.max()) if count else 0
    reasons = []
    if int(supported_depth.sum()) < minimum_pixels:
        reasons.append("insufficient_observed_depth")
    if int((raw_mask & occluder).sum()) > observed_count:
        reasons.append("observation_occluded")
    if int((rendered & occluder).sum()) > predicted_count:
        reasons.append("prediction_occluded")
    if largest < observed_count - largest:
        reasons.append("fragmented_observation")
    if previous_mask is None or int((target & previous_mask).sum()) < minimum_pixels:
        reasons.append("unconfirmed_mask_continuity")
    # 양쪽 모두 겹치는 부분보다 겹치지 않는 부분이 많아야 한다.
    # 화면 밖 예측은 관측이 충분하면 별도로 복구 대상으로 삼는다.
    disagreement = (
        intersection < observed_count - intersection
        and intersection < predicted_count - intersection
    )
    lost = bool(
        disagreement or (predicted_count == 0 and observed_count >= minimum_pixels)
    )
    mismatch = []
    if observed_count >= minimum_pixels and predicted_count:
        if intersection < observed_count - intersection:
            mismatch.append("observed_coverage_deficit")
        if intersection < predicted_count - intersection:
            mismatch.append("predicted_foreground_excess")
    pixels = common & supported_depth
    return {
        "observed_pixels": observed_count,
        "predicted_pixels": predicted_count,
        "intersection_pixels": intersection,
        "depth_pixels": int(supported_depth.sum()),
        "rendered_pixels": int(rendered.sum()),
        "largest_component_pixels": largest,
        "iou": intersection / union if union else None,
        "precision": intersection / predicted_count if predicted_count else 0.0,
        "recall": intersection / observed_count if observed_count else 0.0,
        "depth_median_abs_m": (
            float(np.median(np.abs(render_depth[pixels] - depth[pixels])))
            if pixels.any()
            else None
        ),
        "depth_common_pixels": int(pixels.sum()),
        "model_mismatch_reasons": mismatch,
        "lost": lost,
        "defer_reasons": reasons,
        "request_registration": lost and not reasons,
    }


def choose_registration(tracked, candidate, scores, common_depth_errors=None):
    """가시 정합과 같은 호출의 RGB-D 점수가 함께 좋아져야 선택한다."""
    if (
        candidate["lost"]
        or candidate["defer_reasons"]
        or candidate.get("model_mismatch_reasons")
        or candidate.get("depth_extent_mismatch")
    ):
        return False, "candidate_observation_unsupported"
    # 과소 예측의 높은 precision을 고정하면 coverage 복구를 막는다.
    # 후보의 양쪽 가시 지지 여부는 위 mismatch 검사로, 개선은 IoU/RGB-D/공통 깊이로 판단한다.
    if not candidate["iou"] > (tracked["iou"] or 0.0):
        return False, "candidate_mask_not_better"
    if not np.isfinite(scores).all() or not scores[1] > scores[0]:
        return False, "candidate_rgbd_score_not_better"
    if (
        common_depth_errors is not None
        and common_depth_errors[1] > common_depth_errors[0]
    ):
        return False, "candidate_common_depth_worse"
    return True, "registration_accepted"


def depth_extent_evidence(render_depth, depth, mask, occluder, bounds, minimum_pixels):
    """같은 픽셀의 관측 깊이 다수가 메시 전체 z 범위 한쪽 밖인지 검사한다."""
    support = mask & ~occluder & (render_depth > 0) & np.isfinite(depth) & (depth > 0)
    n = int(support.sum())
    before = int((depth[support] < bounds[0]).sum())
    behind = int((depth[support] > bounds[1]).sum())
    mismatch = bool(
        n >= minimum_pixels and max(before, behind) > n - max(before, behind)
    )
    return {
        "depth_extent_mismatch": mismatch,
        "depth_extent_pixels": n,
        "observed_before_mesh_pixels": before,
        "observed_behind_mesh_pixels": behind,
        "mesh_depth_bounds_m": [float(x) for x in bounds],
    }


class TrackingRecovery:
    """공통 실패 진단, GPU 가시 표면 평가, 상태를 보존하는 재등록 후보 비교."""

    def __init__(self, est, mesh, k, minimum_pixels):
        import torch

        self.est, self.k, self.minimum_pixels = est, k, minimum_pixels
        self.vertices = torch.as_tensor(
            np.asarray(mesh.vertices), dtype=torch.float32, device="cuda"
        )
        self.faces = torch.as_tensor(
            np.asarray(mesh.faces), dtype=torch.int32, device="cuda"
        )
        self.kt = torch.as_tensor(k, dtype=torch.float32, device="cuda")
        self.previous_mask = None
        self.depth_episode_attempted = False
        axes = np.asarray(mesh.bounding_box_oriented.primitive.transform[:3, :3])
        self.registration_symmetries = np.asarray(
            [np.eye(3)] + [2*np.outer(axis, axis)-np.eye(3) for axis in axes.T]
        )

    def render(self, pose, shape):
        """주어진 물체 자세를 관측 해상도의 깊이 영상으로 렌더링한다."""
        import torch
        import nvdiffrast.torch as dr
        from .common import camera_to_clip

        if not valid_pose(pose):
            return np.zeros(shape, np.float32)
        with torch.no_grad():
            p = torch.as_tensor(pose, dtype=torch.float32, device="cuda")
            vertices = self.vertices @ p[:3, :3].T + p[:3, 3]
            clip = camera_to_clip(vertices[None], self.kt, (shape[1], shape[0]))
            raster, _ = dr.rasterize(
                self.est.glctx,
                clip.contiguous(),
                self.faces,
                resolution=list(shape),
                grad_db=False,
            )
            z, _ = dr.interpolate(
                vertices[None, :, 2:3].contiguous(), raster, self.faces
            )
            return (z[0, ..., 0] * (raster[0, ..., 3] > 0)).flip(0).cpu().numpy()

    def inspect(self, pose, depth, raw_mask, occluder):
        """렌더 깊이와 관측 깊이·마스크를 비교해 현재 자세의 추적 근거를 수집한다."""
        rendered = self.render(pose, depth.shape)
        evidence = tracking_evidence(
            rendered, depth, raw_mask, occluder, self.previous_mask, self.minimum_pixels
        )
        evidence["numerically_valid"] = valid_pose(pose)
        if evidence["numerically_valid"]:
            import torch

            p = torch.as_tensor(pose, dtype=torch.float32, device=self.vertices.device)
            z = self.vertices @ p[2, :3] + p[2, 3]
            evidence.update(
                depth_extent_evidence(
                    rendered,
                    depth,
                    raw_mask,
                    occluder,
                    (float(z.min()), float(z.max())),
                    self.minimum_pixels,
                )
            )
            # 관측 다수가 메시 전체보다 앞/뒤에 있으면 2D coverage 문턱과 독립적인 불일치다.
            evidence["request_registration"] = bool(
                evidence["request_registration"]
                or (evidence["depth_extent_mismatch"] and not evidence["defer_reasons"])
            )
        return rendered, evidence

    def alternatives(self, record, pose, rgb, depth, raw_mask, occluder):
        """깊이 불일치에서 첫 후보가 기각되면 남은 후보를 등록 점수 순서로 검사한다."""
        import torch
        from Utils import bilateral_filter_depth, erode_depth

        rendered = self.render(pose, depth.shape)
        selection = record["registration_selection"]
        first_rank = selection["selected_rank_zero_based"]
        checked = 0
        filtered_depth = None
        est = self.est
        for row in record["registration_candidates"]["candidates"]:
            angle = row.get("symmetry_reduced_tracked_rotation_delta_deg")
            if (row["rank"] <= first_rank or angle is None
                    or angle > selection["max_degrees"] or row["score"] is None):
                continue
            checked += 1
            candidate = np.asarray(row["pose_original_mesh_to_camera"], dtype=np.float32)
            candidate_render, evidence = self.inspect(candidate, depth, raw_mask, occluder)
            common = (rendered > 0) & (candidate_render > 0) & raw_mask & ~occluder
            common &= np.isfinite(depth) & (depth > 0)
            pixels = int(common.sum())
            errors = None
            if pixels >= self.minimum_pixels:
                errors = [
                    float(np.median(np.abs(z[common] - depth[common])))
                    for z in (rendered, candidate_render)
                ]
            # 관측 기준을 통과할 수 있는 후보만 실제 두 자세의 RGB-D 점수를 계산한다.
            if not choose_registration(record["tracked"], evidence, (0., 1.), errors)[0]:
                continue
            if filtered_depth is None:
                filtered_depth = bilateral_filter_depth(
                    erode_depth(depth, radius=2, device="cuda"), radius=2, device="cuda"
                )
            inverse_center = np.linalg.inv(_numpy(est.get_tf_to_centered_mesh()))
            pair = np.stack([pose, candidate]) @ inverse_center
            scores, _ = est.scorer.predict(
                mesh=est.mesh, mesh_tensors=est.mesh_tensors, rgb=rgb, depth=filtered_depth,
                K=self.k, ob_in_cams=pair, normal_map=None, glctx=est.glctx,
                mesh_diameter=est.diameter, get_vis=False,
            )
            scores = _numpy(scores).reshape(-1)
            accepted, reason = choose_registration(record["tracked"], evidence, scores, errors)
            if accepted:
                record.update(
                    first_decision=record["decision"], decision=reason,
                    fallback_rank=row["rank"], fallback_checked=checked, candidate=evidence,
                    comparison_depth_errors_m=errors, comparison_depth_pixels=pixels,
                    pair_scores=scores.tolist(),
                )
                est.pose_last = torch.as_tensor(
                    candidate @ inverse_center, dtype=torch.float32, device="cuda"
                )
                return candidate
        record.update(fallback_rank=None, fallback_checked=checked)
        return pose

    def compare(self, pose, rgb, depth, raw_mask, occluder, iterations):
        """현재 프레임의 track 결과를 평가한다. register의 부수 상태/난수도 복원한다."""
        import torch
        from Utils import erode_depth, bilateral_filter_depth

        est = self.est
        rendered, tracked = self.inspect(pose, depth, raw_mask, occluder)
        record = {
            "tracked": tracked,
            "decision": "tracking_kept",
            "registration_attempted": False,
        }
        if tracked.get("model_mismatch_reasons") and not tracked["lost"]:
            record["decision"] = "model_mismatch"
        if tracked["defer_reasons"]:
            record["decision"] = "observation_uncertain"
        depth_episode = bool(
            tracked.get("depth_extent_mismatch") and not tracked["defer_reasons"]
        )
        if not depth_episode:
            self.depth_episode_attempted = False
        suppressed = bool(
            depth_episode
            and not tracked["lost"]
            and getattr(self, "depth_episode_attempted", False)
        )
        if suppressed:
            record.update(
                decision="depth_mismatch_unresolved",
                registration_suppressed_reason="same_depth_mismatch_episode",
            )
        if tracked["request_registration"] and not suppressed:
            if depth_episode:
                self.depth_episode_attempted = True
            record["registration_attempted"] = True
            # register는 pose_last 외에도 후보/마스크 등의 상태와 전역 난수를 바꾼다.
            # 후보를 시험한 뒤 추적 상태를 복원하고 채택한 자세만 다음 프레임에 전달한다.
            saved = est.__dict__.copy()
            updates = (est.refiner.last_trans_update, est.refiner.last_rot_update)
            rng = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all(),
            )
            cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
            candidate = None
            try:
                # 추적의 임시 렌더 버퍼 캐시를 비워 대규모 등록 후보 렌더에 공간을 돌려준다.
                torch.cuda.empty_cache()
                est.pose_last = None
                candidate = _numpy(
                    est.register(
                        K=self.k,
                        rgb=rgb,
                        depth=depth,
                        ob_mask=raw_mask & ~occluder,
                        iteration=iterations,
                    )
                ).reshape(4, 4)
                initialized = est.pose_last is not None
                record["registration_candidates"] = (
                    registration_candidates(est, pose) if initialized
                    else {"status": "registration_fallback", "candidates": []}
                )
                if initialized and valid_pose(pose):
                    rank, selection = continuous_registration_rank(
                        record["registration_candidates"], pose, self.registration_symmetries
                    )
                    record["registration_reference_original_mesh_to_camera"] = pose.tolist()
                    record["registration_selection"] = selection
                    if rank is None:
                        candidate = None
                    elif rank != 0:
                        row = next(row for row in record["registration_candidates"]["candidates"] if row["rank"] == rank)
                        candidate = np.asarray(row["pose_original_mesh_to_camera"], dtype=candidate.dtype)
                    # 최고 점수 후보가 선택되면 register()가 반환한 자세를 그대로 쓴다.
                else:
                    record["registration_selection"] = {"mode": "unrestricted_missing_tracking_reference"}
                if initialized and candidate is not None and valid_pose(candidate):
                    candidate_render, evidence = self.inspect(
                        candidate, depth, raw_mask, occluder
                    )
                    record["candidate"] = evidence
                    # 공식 scorer의 centered-mesh 좌표 규약. 출력 pose와 혼동하지 않는다.
                    center_tf = _numpy(est.get_tf_to_centered_mesh())
                    pair = np.stack([pose, candidate]) @ np.linalg.inv(center_tf)
                    filtered = bilateral_filter_depth(
                        erode_depth(depth, radius=2, device="cuda"),
                        radius=2,
                        device="cuda",
                    )
                    scores, _ = est.scorer.predict(
                        mesh=est.mesh,
                        mesh_tensors=est.mesh_tensors,
                        rgb=rgb,
                        depth=filtered,
                        K=self.k,
                        ob_in_cams=pair,
                        normal_map=None,
                        glctx=est.glctx,
                        mesh_diameter=est.diameter,
                        get_vis=False,
                    )
                    scores = _numpy(scores).reshape(-1)
                    record["pair_scores"] = [
                        float(s) if np.isfinite(s) else None for s in scores
                    ]
                    common = (
                        (rendered > 0) & (candidate_render > 0) & raw_mask & ~occluder
                    )
                    common &= np.isfinite(depth) & (depth > 0)
                    record["comparison_depth_pixels"] = int(common.sum())
                    errors = None
                    if common.sum() >= self.minimum_pixels:
                        errors = [
                            float(np.median(np.abs(d[common] - depth[common])))
                            for d in (rendered, candidate_render)
                        ]
                    record["comparison_depth_errors_m"] = errors
                    accepted, reason = choose_registration(
                        tracked, evidence, scores, errors
                    )
                    record["decision"] = reason
                    if accepted:
                        pose = candidate
                else:
                    record["decision"] = (
                        "registration_no_continuous_candidate"
                        if record.get("registration_selection", {}).get("reason") == "no_eligible_candidate_keep_track"
                        else "registration_invalid_or_fallback"
                    )
            finally:
                est.__dict__.clear()
                est.__dict__.update(saved)
                est.refiner.last_trans_update, est.refiner.last_rot_update = updates
                random.setstate(rng[0])
                np.random.set_state(rng[1])
                torch.set_rng_state(rng[2])
                torch.cuda.set_rng_state_all(rng[3])
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = (
                    cudnn
                )
            if record["decision"] == "registration_accepted":
                centered = pose @ np.linalg.inv(_numpy(est.get_tf_to_centered_mesh()))
                est.pose_last = torch.as_tensor(
                    centered, dtype=torch.float32, device="cuda"
                )
        if (depth_episode and record["registration_attempted"]
                and record.get("candidate") is not None
                and record["decision"] != "registration_accepted"):
            pose = self.alternatives(record, pose, rgb, depth, raw_mask, occluder)
        self.previous_mask = (raw_mask & ~occluder).copy()
        chosen = (
            record.get("candidate")
            if record["decision"] == "registration_accepted"
            else tracked
        )
        record["tracking_supported"] = bool(
            not chosen["lost"]
            and not chosen["defer_reasons"]
            and not chosen.get("model_mismatch_reasons")
            and not chosen.get("depth_extent_mismatch")
        )
        return pose, record


def cluster_poses(angle_diff, dist_diff, poses_in, symmetry_tfs):
    """공식 mycpp.cluster_poses의 순서 보존 greedy 군집화를 NumPy로 계산한다.

    원본: FoundationPose/mycpp/src/app/pybind_api.cpp 및 Utils.cpp.
    거리 비교 → 대칭 변환 적용 → SO(3) 지오데식 각도 비교 순서와 strict threshold를 유지한다.
    네트워크 추론이나 GPU 연산은 사용하지 않는다.
    """
    poses = np.asarray(poses_in, dtype=np.float32)
    symmetries = np.asarray(symmetry_tfs, dtype=np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("poses must have shape (N,4,4)")
    if symmetries.ndim != 3 or symmetries.shape[1:] != (4, 4) or not len(symmetries):
        raise ValueError("symmetry_tfs must have shape (S,4,4), S>=1")
    if not np.isfinite(poses).all() or not np.isfinite(symmetries).all():
        raise ValueError("Non-finite clustering inputs")
    if not len(poses):
        return poses.copy()
    kept = [poses[0]]
    threshold = np.float32(float(angle_diff) / 180 * np.pi)
    for current in poses[1:]:
        clusters = np.asarray(kept)
        near = np.linalg.norm(clusters[:, :3, 3] - current[:3, 3], axis=1) < dist_diff
        if near.any():
            rotations = (current[None] @ symmetries)[:, :3, :3]
            trace = np.einsum("sij,kij->ks", rotations, clusters[near, :3, :3])
            angles = np.arccos(np.clip((trace - 1) / 2, -1, 1))
            if (angles < threshold).any():
                continue
        kept.append(current)
    return np.asarray(kept, dtype=np.float32)


def bounded_candidate_render(render):
    """독립 후보의 렌더만 분할한다. 모든 후보·정점·출력 순서를 유지한다."""
    from functools import wraps
    import inspect
    import torch

    signature = inspect.signature(render)

    @wraps(render)
    def bounded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        poses = bound.arguments["ob_in_cams"]
        if len(poses) <= 32:
            return render(*args, **kwargs)
        arguments = dict(bound.arguments)
        extra = arguments.pop("extra", {})
        outputs, xyz = [], []
        for start in range(0, len(poses), 32):
            part = dict(arguments, ob_in_cams=poses[start : start + 32], extra={})
            if arguments.get("bbox2d") is not None:
                part["bbox2d"] = arguments["bbox2d"][start : start + 32]
            outputs.append(render(**part))
            xyz.append(part["extra"]["xyz_map"])
        extra["xyz_map"] = torch.cat(xyz, dim=0)
        return tuple(
            None if outputs[0][i] is None else torch.cat([x[i] for x in outputs], dim=0)
            for i in range(3)
        )

    return bounded


def bounded_candidate_warp(warp):
    """후보별 같은 역투영을 분할해 전체 해상도 임시 grid의 크기를 제한한다."""
    from functools import wraps
    import torch

    @wraps(warp)
    def bounded(src, M, dsize, *args, **kwargs):
        if len(src) <= 32:
            return warp(src, M, dsize, *args, **kwargs)
        return torch.cat(
            [
                warp(
                    src[start : start + 32],
                    M[start : start + 32] if len(M) == len(src) else M,
                    dsize,
                    *args,
                    **kwargs,
                )
                for start in range(0, len(src), 32)
            ],
            dim=0,
        )

    bounded._bounded_candidates = True
    return bounded


def bounded_render_projection(module):
    """공식 렌더 식은 유지하고 pose×vertex×4×4 방송 임시 배열을 제거한다."""
    import inspect
    import Utils

    original = Utils.nvdiffrast_render
    if getattr(original, "_bounded_projection", False):
        return
    source = inspect.getsource(original)
    replacements = {
        "pts_cam = transform_pts(pos, ob_in_cams)": "pts_cam = pos @ ob_in_cams[:, :3, :3].transpose(-1, -2) + ob_in_cams[:, None, :3, 3]",
        "pos_clip = (mtx[:,None]@pos_homo[None,...,None])[...,0]": "pos_clip = pos_homo @ mtx.transpose(-1, -2)",
        "vnormals_cam = transform_dirs(vnormals, ob_in_cams)": "vnormals_cam = vnormals @ ob_in_cams[:, :3, :3].transpose(-1, -2)",
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise RuntimeError(
                "FoundationPose render source differs from the verified projection contract"
            )
        source = source.replace(before, after)
    namespace = dict(Utils.__dict__)
    exec(compile(source, "<foundationpose-bounded-render>", "exec"), namespace)
    optimized = bounded_candidate_render(namespace["nvdiffrast_render"])
    optimized._bounded_projection = True
    optimized._original_render = original
    targets = [Utils, module]
    for name in ("PoseRefinePredictor", "ScorePredictor"):
        cls = getattr(module, name, None)
        target = sys.modules.get(getattr(cls, "__module__", ""))
        if target is not None:
            targets.append(target)
    for target in targets:
        target.nvdiffrast_render = optimized
    import kornia.geometry.transform as transform

    if not getattr(transform.warp_perspective, "_bounded_candidates", False):
        transform.warp_perspective = bounded_candidate_warp(transform.warp_perspective)


def windows_foundationpose(module):
    """원본 클래스/모델은 유지하고 누락 확장과 Unix 임시 파일 경로만 보완한다."""
    if not callable(getattr(getattr(module, "mycpp", None), "cluster_poses", None)):
        module.mycpp = SimpleNamespace(cluster_poses=cluster_poses)
        logging.warning(
            "mycpp unavailable: using equivalent NumPy pose clustering on CPU"
        )

    class WindowsFoundationPose(module.FoundationPose):
        def __setattr__(self, name, value):
            # np.float64 지름으로 만든 torch.tensor(offsets)는 double이 된다.
            # Python float로 유지하면 원본 crop 코드의 기본 float32와 일치한다.
            if name == "diameter":
                value = float(value)
            # 원본 reset_object의 self.mesh_path 지정 시점에 경로를 정규화한다.
            if (
                name == "mesh_path"
                and isinstance(value, str)
                and value.startswith("/tmp/")
            ):
                value = str(Path(tempfile.gettempdir()) / Path(value).name)
            super().__setattr__(name, value)

    return WindowsFoundationPose


def select_state(forward, mesh):
    """상자 중심을 유지하면서 직전 회전에 가장 가까운 방향을 선택한다."""
    r, t = np.asarray(forward["object_R"]), np.asarray(forward["object_t"])
    if r.ndim != 3 or r.shape[1:] != (3, 3) or t.shape != (len(r), 3) or len(r) == 0:
        raise ValueError("Expected nonempty rotations [F,3,3] and translations [F,3]")
    if not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError("Nonfinite forward pose")
    if not np.allclose(r @ r.swapaxes(-1, -2), np.eye(3), atol=1e-4) or not np.allclose(
        np.linalg.det(r), 1.0, atol=1e-4
    ):
        raise ValueError("Forward rotations must be proper orthonormal matrices")
    box = mesh.bounding_box_oriented
    c = np.asarray(box.primitive.transform[:3, 3])
    axes = np.asarray(box.primitive.transform[:3, :3])
    symmetries = [np.eye(3)] + [2 * np.outer(a, a) - np.eye(3) for a in axes.T]
    candidates = np.stack([r @ s for s in symmetries], axis=1)
    translations = np.stack(
        [t + (c - s @ c) @ r.swapaxes(-1, -2) for s in symmetries], axis=1
    )
    source = np.zeros(
        len(r), dtype=np.int32
    )  # 첫 프레임은 정방향 추적 자세를 사용한다.
    for f in range(1, len(r)):
        relative = candidates[f] @ candidates[f - 1, source[f - 1]].T
        angles = np.arccos(
            np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
        )
        source[f] = int(
            np.argmin(angles)
        )  # 각도가 같으면 후보 목록에서 앞선 자세를 선택한다.
    index = np.arange(len(r))
    state = {k: np.asarray(v).copy() for k, v in forward.items()}
    state.update(
        object_R=candidates[index, source],
        object_t=translations[index, source],
        source=source,
    )
    return state, dict(
        method="forward_box_branch_continuity",
        initial_branch=0,
        changed_frames=int((source != 0).sum()),
        branch_switch_frames=(np.flatnonzero(source[1:] != source[:-1]) + 1).tolist(),
        rule="minimum adjacent SO(3) angle, fixed candidate-order tie break; preserve box center",
        limitation="fast true rotations or nonsymmetric shape can make nearest branch incorrect",
    )


def select_orientation(ctx):
    """추적한 물체 자세의 방향을 시간 연속성에 따라 선택한다."""
    import trimesh

    base = Path(ctx["cache"])
    p = base / "foundationpose/object.npz"
    with np.load(p, allow_pickle=False) as z:
        forward = {k: z[k].copy() for k in z.files}
    mesh = trimesh.load(base / "sam3d/object.glb", force="mesh")
    state, report = select_state(forward, mesh)
    np.savez_compressed(base / "foundationpose/object_forward.npz", **forward)
    np.savez_compressed(p, **state)
    (base / "foundationpose/orientation_selection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def run(ctx):
    """물체를 초기 등록한 뒤 프레임별로 추적하고 복구 여부를 판단한다."""
    import trimesh

    spec, repo, cache = model_setup(ctx, "foundationpose")
    import estimater as foundationpose_module

    bounded_render_projection(foundationpose_module)
    FoundationPose = foundationpose_module.FoundationPose
    if sys.platform == "win32":
        FoundationPose = windows_foundationpose(foundationpose_module)
    ScorePredictor = foundationpose_module.ScorePredictor
    PoseRefinePredictor = foundationpose_module.PoseRefinePredictor
    import nvdiffrast.torch as dr
    from .common import frame_paths

    mesh = trimesh.load(cache / "sam3d" / "object.glb", force="mesh")
    k = np.load(cache / "moge" / "K.npy").astype(np.float32)
    output = cache / "foundationpose"
    output.mkdir(parents=True, exist_ok=True)
    scorer, refiner, glctx = shared_model(
        ctx,
        "foundationpose",
        lambda: (ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()),
    )
    refiner.last_trans_update = None
    refiner.last_rot_update = None
    # 객체 중심/rotation grid/pose_last는 영상별 새 estimator에만 보관한다.
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        glctx=glctx,
        debug=0,
        debug_dir=str(output / "debug"),
    )
    recovery = TrackingRecovery(est, mesh, k, spec["minimum_pixels"])
    frames = frame_paths(ctx["frames"])
    f = len(frames)
    poses = np.zeros((f, 4, 4))
    valid = np.zeros(f, bool)
    initialized = False
    supported = np.zeros(f, bool)
    decisions = []
    for t, frame in enumerate(frames):
        rgb = np.array(Image.open(frame).convert("RGB"), copy=True)
        with np.load(cache / "moge" / f"{t:06d}.npz") as d:
            depth = np.where(d["valid"], d["depth"], 0).astype(np.float32)
        raw_mask = (
            np.asarray(Image.open(cache / "sam3" / "object" / f"{t:06d}.png")) > 0
        )
        hand_occluder = load_hand_mask_roles(cache, t).occluder
        mask = raw_mask & ~hand_occluder
        if (mask & (depth > 0)).sum() < spec["minimum_pixels"]:
            initialized = False  # 다시 보이면 공통 규칙으로 재등록한다.
            recovery.previous_mask = mask.copy()
            recovery.depth_episode_attempted = False
            decisions.append(
                {
                    "frame": t,
                    "decision": "insufficient_observed_depth",
                    "tracking_supported": False,
                    "registration_attempted": False,
                }
            )
            continue
        was_tracking = initialized
        if initialized:
            pose = est.track_one(
                rgb=rgb, depth=depth, K=k, iteration=spec["track_iterations"]
            )
        else:
            # register는 내부 깊이 필터 후 관측이 적으면 fallback pose만 반환할 수 있다.
            # pose_last를 확인해 그 반환을 성공한 신경망 초기화로 오인하지 않는다.
            est.pose_last = None
            pose = est.register(
                K=k,
                rgb=rgb,
                depth=depth,
                ob_mask=mask,
                iteration=spec["register_iterations"],
            )
            if est.pose_last is None:
                recovery.previous_mask = mask.copy()
                decisions.append(
                    {
                        "frame": t,
                        "decision": "registration_fallback",
                        "tracking_supported": False,
                        "registration_attempted": True,
                    }
                )
                continue
        pose = _numpy(pose).reshape(4, 4)
        if was_tracking and valid_pose(pose):
            pose, record = recovery.compare(
                pose, rgb, depth, raw_mask, hand_occluder, spec["register_iterations"]
            )
        else:
            _, evidence = recovery.inspect(pose, depth, raw_mask, hand_occluder)
            record = {
                "decision": (
                    "initial_registration" if valid_pose(pose) else "invalid_pose"
                ),
                "tracked": evidence,
                "registration_attempted": not was_tracking,
                "tracking_supported": not evidence["lost"]
                and not evidence["defer_reasons"]
                and not evidence.get("model_mismatch_reasons")
                and not evidence.get("depth_extent_mismatch")
                and valid_pose(pose),
            }
            if not was_tracking:
                record["registration_candidates"] = registration_candidates(est)
            recovery.previous_mask = mask.copy()
            recovery.depth_episode_attempted = bool(
                evidence.get("depth_extent_mismatch") and not evidence["defer_reasons"]
            )
        valid[t] = valid_pose(pose)
        record["frame"] = t
        if "registration_candidates" in record:
            previous = poses[t - 1] if t > 0 and valid[t - 1] else None
            add_previous_frame_deltas(record["registration_candidates"], previous)
        decisions.append(record)
        supported[t] = record["tracking_supported"]
        if valid[t]:
            poses[t] = pose
        initialized = bool(valid[t])
        print(
            f"FoundationPose {t+1}/{f} valid={valid[t]} supported={supported[t]} "
            f'decision={record["decision"]}',
            flush=True,
        )
    r = interpolate(poses[:, :3, :3], valid, rotations=True)
    t = interpolate(poses[:, :3, 3], valid)
    np.savez_compressed(
        output / "object.npz",
        object_R=r,
        object_t=t,
        valid=valid,
        tracking_supported=supported,
    )
    (output / "tracking.json").write_text(
        json.dumps(
            {
                "method": "visible_consensus_rgbd_recovery",
                "valid_semantics": "numerical pose validity; tracking_supported is separate",
                "frames": decisions,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    select_orientation(ctx)
