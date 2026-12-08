import argparse
from dataclasses import asdict
import json
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import (ROOT, VIDEO, INTRINSICS, FRAMES, PREPARATION,
                    OUTPUT, VISUAL, COLMAP_MODEL, Config, make_intrinsics, scale_intrinsics)
from geometry import camera_center
from sfm import (Frame, Match, detect_features, match_frames, build_tracks,
                 reconstruct, reconstruction_metrics)
from colmap import read_model, compare_cameras, run_colmap

def write_json(path, obj):
    r"""
    Create the output directory and save a JSON-serializable object.

    Input: path: destination Path, obj: JSON-serializable object.
    Return: None. Save JSON to path.
    """
    
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

def read_image(path):
    r"""
    Read an image through a byte buffer to support Korean file paths on Windows.

    Input: path: image file Path.
    Return: a BGR image array with shape (H,W,3).
    """
    
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image

def write_image(path, image):
    r"""
    Encode an image and save the encoded bytes.

    Input: path: destination image Path, image: image array.
    Return: None. Save the encoded image to path.
    """
    
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(path)

def extract_frames(video, directory, cfg):
    r"""
    Read video metadata and sample the entire video at regular time intervals,
    saving frames at their original resolution and a manifest.

    Input: video: video Path, directory: frame directory, cfg: run settings.
    Return: manifest: a dictionary containing extracted frames and video metadata.
    """
    
    # Open the video decoder. Use the frames actually decoded rather than a fixed frame count.
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    
    # Disable automatic metadata rotation. The supplied K must match the decoded frame orientation.
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)

    # Read the frame rate f from video metadata.
    fps = capture.get(cv2.CAP_PROP_FPS)

    # Stop if FPS is unavailable or nonpositive, since the time interval \Delta t cannot be converted to frame indices.
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video FPS is unavailable; cannot sample at a time interval.")
    directory.mkdir(parents=True, exist_ok=True)

    # Collect each extracted frame's filename, timestamp, source size, and processed size.
    entries = []
    # Start the source video frame index n at zero.
    index = 0
    try:
        while True:
            # Decode the next video frame. A false ok indicates end of file or a decoding failure.
            ok, image = capture.read()
            if not ok:
                break

            # With k frames already saved, the next target index is round(k\Delta t f).
            # Save a frame when n reaches this target. For f = 30 and \Delta t = 1, the indices are 0, 30, 60, ... .
            if index >= round(len(entries) * cfg.frame_interval_seconds * fps):
                # Read the decoded image height and width. Save the image at its original size.
                h, w = image.shape[:2]
                # Zero-pad the source index so that filenames sort chronologically.
                name = f"frame_{index:06d}.png"
                write_image(directory / name, image)
                # The timestamp is t = n/f. Record source and processed sizes to associate K with the frame resolution.
                entries.append({"name": name, "video_frame": index,
                                "timestamp_seconds": index / fps if fps > 0 else None,
                                "source_size": [w, h], "processed_size": [w, h]})
            # Increment the source frame index regardless of whether a frame was extracted.
            index += 1
    finally:
        capture.release()
    if len(entries) < 2:
        raise ValueError("At least two frames must be extracted.")
    
    # Save FPS, settings, and frame metadata as JSON so that later stages read the same frames.
    manifest = {"video": os.path.relpath(video, ROOT), "fps": fps, "config": asdict(cfg), "frames": entries}
    write_json(directory / "manifest.json", manifest)
    return manifest

def load_frames(directory, cfg):
    r"""
    Read the images listed in the manifest and extract SIFT features.
    All frames share the same size and K.

    Input: directory: frame directory, cfg: SIFT settings.
    Return: frames: a list of Frame objects, manifest: frame metadata dictionary.
    """
    
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    sizes = {tuple(e["processed_size"]) for e in manifest["frames"]}
    if len(sizes) != 1:
        raise ValueError("This baseline requires a shared image size and K.")
    frames = []
    for entry in manifest["frames"]:
        frames.append(detect_features(entry["name"], read_image(directory / entry["name"]), cfg))
    return frames, manifest

def draw_matches(frames, pair, path, inliers_only=False):
    r"""
    Visualize a subset of the matches.

    Input: frames: a list of Frame objects, pair: Match, path: figure Path, inliers_only: whether to display only verified matches.
    Return: None. Save the matching visualization.
    """
    
    a, b = frames[pair.i], frames[pair.j]
    indices = pair.indices[pair.verified] if inliers_only else pair.indices
    canvas = np.hstack((a.image.copy(), b.image.copy()))
    rng = np.random.default_rng(7)
    for ka, kb in indices[:150]:
        p = tuple(np.rint(a.xy[ka]).astype(int))
        q = tuple(np.rint(b.xy[kb] + [a.image.shape[1], 0]).astype(int))
        color = tuple(int(v) for v in rng.integers(40, 255, 3))
        cv2.line(canvas, p, q, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, color, 1)
        cv2.circle(canvas, q, 3, color, 1)
    write_image(path, canvas)

def plot_cloud(points, colors, poses, path, title):
    r"""
    Plot points and camera centers. Display bounds affect only the figure and do not remove model coord.

    Input: points: (N,3) world coord., colors: (N,3) RGB, poses: pose dictionary, path: figure Path, title: figure title.
    Return: None. Save a figure of the point cloud and camera centers.

    The scatter plot uses world coord.; pose translation t is not the camera position.
    Use camera center C = -R^T @ t and world-frame optical axis R^T @ [0,0,1]^T.
    Points outside the display bounds are omitted only from the figure.
    """
    
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    # Reshape point coord. to (N,3), or (0,3) when empty.
    points = np.asarray(points).reshape(-1, 3)
    # Reshape RGB colors to (N,3) in the same point order.
    colors = np.asarray(colors).reshape(-1, 3)
    # Compute C_i = -R_i^T @ t_i for each pose to obtain the estimated camera center in world coord.
    centers = np.array([camera_center(poses[n]) for n in sorted(poses)]).reshape(-1, 3)
    # Exclude nonfinite points from the figure without modifying the saved model.
    finite = np.isfinite(points).all(axis=1)
    # Set display bounds, plot 3D points, camera centers, the trajectory, and viewing directions, and save the figure.
    points, colors = points[finite], colors[finite]
    bounds = np.quantile(points, [.01, .99], axis=0) if len(points) else np.empty((0, 3))
    data = np.vstack([bounds, centers])
    if len(data):
        low, high = data.min(0), data.max(0)
        middle = low + (high - low) / 2
        radius = max(float(np.max(high - low)) * .55, .1)
    else:
        middle, radius = np.zeros(3), .1
    visible = ((points >= middle - radius) & (points <= middle + radius)).all(axis=1)
    hidden = int((~visible).sum()) + int((~finite).sum())
    points, colors = points[visible], colors[visible]
    if len(points):
        step = max(1, int(np.ceil(len(points) / 30000)))
        X = points[::step]
        ax.scatter(*X.T, c=colors[::step] / 255.0, s=2, alpha=0.7)
    if len(centers):
        ax.scatter(*centers.T, c="crimson", marker="^", s=30, label="Camera centers")
        ax.plot(*centers.T, color="crimson", linewidth=1, alpha=.7)
        for name, pose in poses.items():
            C = camera_center(pose)
            direction = pose[0].T @ np.array([0, 0, 1.0])
            ax.quiver(*C, *direction, length=radius * .07, color="crimson")
        ax.legend(loc="upper right")
    ax.set_xlim(middle[0]-radius, middle[0]+radius)
    ax.set_ylim(middle[1]-radius, middle[1]+radius)
    ax.set_zlim(middle[2]-radius, middle[2]+radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel="World X (arbitrary units)", ylabel="World Y (arbitrary units)",
           zlabel="World Z (arbitrary units)", title=title)
    if hidden:
        fig.text(.5, .025, f"Focused display: {hidden} points outside view; saved model unchanged.",
                 ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)

def save_reconstruction(state, frames, K, output, cfg, provenance, manifest):
    r"""
    Save poses, tracks, observations, settings, and metrics as JSON; save world points with RGB colors as PLY.

    Input: state: Reconstruction, frames: a list of Frame objects, K: (3,3), output: destination directory, cfg: settings, provenance: K source, manifest: frame metadata.
    Return: payload: the reconstruction dictionary saved as JSON. Also save a PLY file.
    """

    # Sort track IDs to keep points, colors, and point_ids in the same output order.
    ids = sorted(state.points)
    # Save R, t, and C = -R^T @ t under each image filename.
    poses = {frames[i].name: {"R": R.tolist(), "t": t.tolist(),
                              "center": camera_center((R, t)).tolist()}
             for i, (R, t) in state.poses.items()}
    
    # Record K, settings, the manifest, geometry, accepted observations, and events to document the reconstruction conditions.
    payload = {"K": K.tolist(), "intrinsics_provenance": provenance, "config": asdict(cfg),
               "frame_manifest": manifest,
               "poses": poses, "metrics": reconstruction_metrics(state, frames, K),
               "events": state.events, "point_ids": ids,
               "bundle_adjustment": state.ba,
               "points": [state.points[i].tolist() for i in ids],
               "colors": [state.colors[i].tolist() for i in ids],
               "tracks": state.tracks, "accepted_observations": state.accepted}
    write_json(output / "reconstruction.json", payload)
    with (output / "points.ply").open("w", encoding="ascii") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(ids)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")

        # Write X,Y,Z,R,G,B as one PLY row per point, using the same point ID order as JSON.
        for i in ids:
            f.write(" ".join(map(str, [*state.points[i], *state.colors[i]])) + "\n")
    return payload


def plot_ba(info, path):
    r"""
    Plot sqrt(SSE / observation count). Each observation contributes two pixel residual components.

    Input: info: BA result dictionary, path: figure Path.
    Return: None. Save the RMSE history of the accepted BA result.
    """
    
    if not info.get("performed"):
        if path.exists():
            path.unlink()
        return
    
    # Compute RMSE_k = \sqrt{SSE_k/M} for each recorded SSE; M is the fixed observation count.
    values = np.sqrt(np.array(info["accepted_sse_history"]) / info["observations"])
    fig, ax = plt.subplots(figsize=(7, 4))

    # The x-axis starts with the initial value, followed by recorded optimization updates.
    # These indices need not match nfev, the total number of optimizer function evaluations.
    ax.plot(np.arange(len(values)), values, marker="o", markersize=3)
    ax.set(xlabel="Joint BA iterations (0 = initial)", ylabel="Reprojection RMSE (px)",
           title=f"Bundle adjustment: fixed observations ({info['status']})")
    ax.grid(alpha=.25); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160); plt.close(fig)

def matching_config(cfg):
    r"""
    Record settings that affect features and tracks to check whether the cache remains valid.

    Input: cfg: run settings.
    Return: a settings dictionary used to validate the matching and track cache.
    """
    return {k: getattr(cfg, k) for k in
            ("sift_features", "ratio", "epipolar_px", "min_matches", "seed")}


def read_intrinsics(manifest):
    r"""
    Read fixed K and scale it to the processed frame size. Use the same K for match and sfm.

    Input: frame manifest containing processed_size = (W,H).
    Return: K\in R^{3\times 3} with skew = 0, shared by match and sfm.
    
    fx,fy,cx,cy are JSON values in pixels; source width,height specify the reference resolution of K.
    For a different target size, use S = diag(W_t/W_s,H_t/H_s,1) and K' = S @ K to transform the pixel axes.
    Reject nonzero distortion, which is unsupported by the current pinhole-only implementation.
    """
    p = json.loads(INTRINSICS.read_text(encoding="utf-8-sig"))
    if any(float(v) != 0 for v in p.get("distortion", [])):
        raise ValueError("Nonzero distortion is unsupported. Supply undistorted frames and effective K.")
    return scale_intrinsics(make_intrinsics([p[k] for k in ("fx", "fy", "cx", "cy")]),
                            [p["width"], p["height"]], manifest["frames"][0]["processed_size"])


def prepare_matches(cfg):
    r"""
    Extract SIFT features, verify pairs, build tracks, and save a cache for the SfM stage.

    Input: cfg: run settings.
    Return: None. Cache features, E-verified matches, essential matrices, and tracks.

    E-RANSAC performs calibrated verification, so K is required during matching.
    """
    
    # Read extracted frames and compute SIFT keypoints and descriptors for each frame.
    frames, manifest = load_frames(FRAMES, cfg)

    # Match features for every frame pair and mark matches that pass geometric verification.
    # Prepare fixed K for the E-RANSAC transformation x_n = K^{-1} @ \tilde{x}.
    K = read_intrinsics(manifest)
    # Obtain pairwise E and its inlier mask together. Reuse the same E during initialization.
    pairs = match_frames(frames, K, cfg)

    # Link verified correspondences into tracks presumed to observe the same 3D point.
    tracks, conflicts = build_tracks(pairs)

    # Cache frame names, features, matches, and tracks for the SfM stage.
    write_json(PREPARATION, {
        "frame_names": [f.name for f in frames],
        "matching_config": matching_config(cfg),
        "geometry_model": "essential", "K": K.tolist(),
        "features": [f.xy.tolist() for f in frames],
        "matches": [{"i": p.i, "j": p.j, "indices": p.indices.tolist(),
                     "verified": p.verified.tolist(),
                     "essential": p.essential.tolist() if p.essential is not None else None} for p in pairs],
        "tracks": tracks, "track_conflicts": conflicts})
    
    # Choose the frame pair with the most verified matches as the representative pair.
    representative = max(pairs, key=lambda p: int(p.verified.sum()))
    # Prepare the directory for matching visualizations.
    folder = PREPARATION.parent

    draw_matches(frames, representative, folder / "matches_before_geometry.png")
    draw_matches(frames, representative, folder / "matches_inliers.png", True)
    print(f"Prepared {len(frames)} frames, {len(pairs)} pairs, {len(tracks)} tracks.")
    print(f"Saved: {PREPARATION}")


def load_prepared(cfg):
    r"""
    Check for changes to frames and settings, then restore Frame/Match data from the cache.

    Input: cfg: current run settings.
    Return: frames, pairs, (tracks, conflicts), manifest.
    """
    
    if not PREPARATION.exists():
        raise ValueError("Run --stage match before --stage sfm.")
    cached = json.loads(PREPARATION.read_text(encoding="utf-8"))
    manifest = json.loads((FRAMES / "manifest.json").read_text(encoding="utf-8"))
    names = [e["name"] for e in manifest["frames"]]
    inputs = [FRAMES / n for n in names] + [FRAMES / "manifest.json"]

    # Compare frame names, matching settings, and file modification times with the cache.
    # If they changed, rerun match rather than reusing old xy values and track IDs.
    if (cached.get("geometry_model") != "essential"
            or not np.array_equal(np.asarray(cached.get("K")), read_intrinsics(manifest))
            or names != cached["frame_names"] or matching_config(cfg) != cached["matching_config"]
            or any(p.stat().st_mtime_ns > PREPARATION.stat().st_mtime_ns for p in inputs)):
        raise ValueError("Frames or matching settings changed. Run --stage match again.")
    
    # Restore Frame objects from cached image coord. Set descriptors to None because SfM does not need them.
    frames = [Frame(n, read_image(FRAMES / n), np.array(xy, float).reshape(-1, 2), None)
              for n, xy in zip(names, cached["features"])]
    # Restore essential matrices to avoid repeating E-RANSAC during initialization.
    pairs = [Match(p["i"], p["j"], np.array(p["indices"], int).reshape(-1, 2),
                   np.array(p["verified"], bool),
                   np.array(p["essential"], float) if p["essential"] is not None else None)
             for p in cached["matches"]]
    
    # Convert JSON string keys back to integer image IDs.
    tracks = [{int(i): kp for i, kp in track.items()} for track in cached["tracks"]]
    return frames, pairs, (tracks, cached["track_conflicts"]), manifest


def compare_with_colmap(poses):
    r"""
    Align shared camera centers and save comparison results without treating COLMAP as ground truth.

    Input: poses: a saved model dictionary containing R,t under each filename.
    Return: None. Save COLMAP comparison metrics and a camera-center comparison figure.
    """
    
    if COLMAP_MODEL is None or not all((COLMAP_MODEL / n).exists() for n in
                                      ("cameras.txt", "images.txt", "points3D.txt")):
        raise ValueError("Set COLMAP_MODEL in config.py to an exported COLMAP TXT model.")
    model = read_model(COLMAP_MODEL)
    named = {f: (np.array(p["R"]), np.array(p["t"])) for f, p in poses.items()}
    comparison, aligned, target = compare_cameras(named, model)
    write_json(OUTPUT / "comparison.json", comparison)
    # Plot aligned SfM and COLMAP camera centers, connect corresponding centers, and save the figure.
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.scatter(*aligned.T, label="SfM (aligned)"); ax.scatter(*target.T, label="COLMAP")
    for a, b in zip(aligned, target):
        ax.plot(*np.vstack([a, b]).T, color="gray", linewidth=.8)
    ax.set(xlabel="X", ylabel="Y", zlabel="Z", title="Matched camera centers in COLMAP units")
    VISUAL.mkdir(parents=True, exist_ok=True)
    ax.legend(); fig.tight_layout(); fig.savefig(VISUAL / "comparison.png", dpi=160); plt.close(fig)
    print(f"COLMAP camera-center RMSE: {comparison['camera_center_rmse_baseline_units']:.6f}")


def main():
    r"""
    Dispatch --stage extract/match/sfm/colmap/compare.

    Input: no function arguments. Read --stage from the command line and settings from Config.
    Return: None. Run the selected stage.

    The standard execution order is extract -> match -> sfm.
    match includes feature extraction, E verification with fixed K, and track construction.
    sfm reuses cached E for initialization; later registration uses DLT RANSAC on existing 3D-2D correspondences.
    colmap runs an independent baseline; compare aligns camera centers from two saved models.
    """
    
    parser = argparse.ArgumentParser(description="Three-stage SfM and separate COLMAP comparison; settings in config.py.")
    parser.add_argument("--stage", choices=["extract", "match", "sfm", "colmap", "compare"], required=True,
                        help="Extract, match, reconstruct SfM, run COLMAP, or compare models.")
    args = parser.parse_args()

    # compare: compare COLMAP and SfM results.
    if args.stage == "compare":
        result = OUTPUT / "reconstruction.json"
        if not result.exists():
            raise ValueError("Run --stage sfm before --stage compare.")
        compare_with_colmap(json.loads(result.read_text(encoding="utf-8"))["poses"])
        return
    
    # Read settings from config.py. Data paths and K values are specified separately.
    cfg = Config()
    if (not np.isfinite(cfg.frame_interval_seconds) or cfg.frame_interval_seconds <= 0
            or cfg.ba_iterations <= 0 or cfg.local_ba_iterations <= 0 or cfg.local_ba_cameras < 2):
        parser.error("config.py requires positive frame/BA limits and at least two local BA cameras")

    # Set the OpenCV E-RANSAC seed. DLT RANSAC uses a NumPy generator inside reconstruct.
    cv2.setRNGSeed(cfg.seed)

    # extract: extract frames.
    if args.stage == "extract":
        manifest = extract_frames(VIDEO, FRAMES, cfg)
        if PREPARATION.exists(): PREPARATION.unlink()
        print(f"Extracted {len(manifest['frames'])} frames to {FRAMES}")
        return
    
    # match: prepare matches.
    if args.stage == "match":
        prepare_matches(cfg)
        return
    
    manifest = json.loads((FRAMES / "manifest.json").read_text(encoding="utf-8"))

    # Read the same fixed K used during match.
    K = read_intrinsics(manifest)
    
    # colmap: run the COLMAP reconstruction.
    if args.stage == "colmap":
        run_colmap(FRAMES, K, COLMAP_MODEL, ROOT / "outputs" / "colmap", cfg.seed)
        return
    
    frames, pairs, prepared_tracks, manifest = load_prepared(cfg)
    provenance = {"type": "user_supplied", "file": os.path.relpath(INTRINSICS, ROOT)}

    # sfm: run incremental SfM.
    state = reconstruct(frames, pairs, K, cfg, prepared_tracks=prepared_tracks)

    # Save the final model and metrics, then visualize the saved geometry.
    payload = save_reconstruction(state, frames, K, OUTPUT, cfg, provenance, manifest)
    plot_cloud(payload["points"], payload["colors"], state.poses, VISUAL / "sfm.png", "Incremental SfM")
    plot_cloud([], [], state.poses, VISUAL / "camera_trajectory.png", "Camera trajectory")
    plot_ba(state.ba, VISUAL / "ba_convergence.png")
    print(json.dumps({k: v for k, v in payload["metrics"].items() if k != "ba"}, indent=2))


if __name__ == "__main__":
    main()
