from pathlib import Path
import numpy as np
from geometry import camera_center, align_similarity


def run_colmap(frames, K, destination, work_directory, seed=7):
    r"""
    Run independent COLMAP SIFT extraction, exhaustive matching, and fixed-K mapping; export the largest model.

    Input: frames: frame directory, K: (3,3), destination: TXT model directory, work_directory: run directory, seed: random seed.
    Return: None. Save the selected COLMAP model to destination.

    Use the same frames and shared PINHOLE intrinsics, but let COLMAP compute its own features and matches.
    """
    
    import json
    import tempfile
    import pycolmap as pc

    frames, destination = Path(frames), Path(destination)
    manifest = json.loads((frames / "manifest.json").read_text(encoding="utf-8"))
    
    # Use only frame filenames listed in the manifest; do not include other images in the directory.
    names = [entry["name"] for entry in manifest["frames"]]
    # Require at least two frames and verify that every listed file exists.
    if len(names) < 2 or any(not (frames / name).is_file() for name in names):
        raise ValueError("Extract at least two valid frames before running COLMAP.")
    
    # Create missing parent directories and reuse the existing work directory.
    Path(work_directory).mkdir(parents=True, exist_ok=True)
    # Create a uniquely named run_* directory under work_directory for this run.
    run = Path(tempfile.mkdtemp(prefix="run_", dir=work_directory))
    
    
    database = run / "database.db"  # COLMAP database path for images, features, and pairwise matches.
    sparse = run / "sparse"         # Directory for sparse models produced by incremental mapping.
    sparse.mkdir()
    
    # Create image reader options for the camera model and intrinsic parameters.
    reader = pc.ImageReaderOptions()
    # PINHOLE uses fx,fy,cx,cy and has no distortion parameters.
    reader.camera_model = "PINHOLE"
    
    # Add 0.5 to c_x,c_y to convert OpenCV integer pixel centers to COLMAP half-integer pixel centers.
    # Keep f_x,f_y unchanged. This converts the pixel coord. convention.
    reader.camera_params = ",".join(map(str, [K[0, 0], K[1, 1], K[0, 2] + .5, K[1, 2] + .5]))
    
    # Create COLMAP feature extraction options.
    extraction = pc.FeatureExtractionOptions()
    extraction.num_threads = 8                  # Number of CPU worker threads for feature extraction.
    extraction.sift.max_num_features = 8192     # Maximum number of COLMAP SIFT features retained per image.
    
    # Create options for descriptor matching and geometric verification.
    matching = pc.FeatureMatchingOptions()      
    matching.num_threads = 8                    # Number of CPU worker threads for matching.
    
    # feature extraction
    print("COLMAP: extracting independent SIFT features", flush=True)
    # Use camera_mode = SINGLE so that all frames share the same K.
    pc.extract_features(database, frames, image_names=names, camera_mode=pc.CameraMode.SINGLE,
                        # Pass the camera and SIFT options and compute features on the CPU.
                        reader_options=reader, extraction_options=extraction, device=pc.Device.cpu)
    
    # pairwise matching
    print("COLMAP: matching image pairs", flush=True)
    # Verify every unordered image pair.
    pc.match_exhaustive(database, matching_options=matching, device=pc.Device.cpu)
    
    # Create options for COLMAP incremental reconstruction and BA.
    options = pc.IncrementalPipelineOptions()
    options.num_threads = 8                     # Number of CPU threads for the incremental pipeline.
    options.random_seed = seed  
    options.mapper.random_seed = seed
    options.ba_refine_focal_length = False      # Disable intrinsics refinement during BA.
    options.ba_refine_principal_point = False  
    options.ba_refine_extra_params = False
    options.mapper.abs_pose_refine_focal_length = False # Keep focal length and extra parameters fixed during camera registration as well.
    options.mapper.abs_pose_refine_extra_params = False
    
    # Start mapping with fixed K.
    print("COLMAP: incremental reconstruction with fixed K", flush=True)
    # Run incremental SfM using the database matches and original frames.
    models = pc.incremental_mapping(database, frames, sparse, options=options)
    
    # Report failure if no model is reconstructed, since export and comparison cannot proceed.
    if not models:
        raise RuntimeError(f"COLMAP did not reconstruct a model. Run files: {run}")
    
    # Export each reconstructed model in TXT format.
    for model_id, model in models.items():
        exported = run / f"model_{model_id}_txt"
        exported.mkdir()
        model.write_text(exported)
        
    # Select the model with the most registered images; break ties by the number of points.
    model = max(models.values(), key=lambda m: (m.num_reg_images(), m.num_points3D()))
    destination.mkdir(parents=True, exist_ok=True)
    model.write_text(destination)
    print(f"COLMAP: {model.num_reg_images()} cameras, {model.num_points3D()} points; TXT: {destination}", flush=True)

def quaternion_to_rotation(q):
    r"""
    Convert COLMAP's scalar-first quaternion q = (q_w,q_x,q_y,q_z) to a (3,3) rotation matrix.
    Input: q with length 4.
    Return: COLMAP world-to-camera rotation R.
    """
    # Convert (q_w,q_x,q_y,q_z) to a float array.
    q = np.asarray(q, float)
    # Compute \|q\|_2 = \sqrt{q_w^2 + q_x^2 + q_y^2 + q_z^2}.
    norm = np.linalg.norm(q)
    
    # Reject a zero quaternion, which does not define a rotation.
    if norm < 1e-12:
        raise ValueError("Invalid zero quaternion.")
    
    w, x, y, z = q / norm
    
    # Apply the rotation formula for a unit quaternion.
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def read_model(directory):
    r"""
    Read cameras.txt, images.txt, and points3D.txt. Image poses use the world-to-camera convention.

    Input: directory: COLMAP TXT model directory.
    Return: a dictionary containing cameras, images, points:(N,3), and colors:(N,3).
    """
    
    directory = Path(directory)
    cameras, images, points, colors = {}, {}, [], []
    
    # Each data row describes one camera model.
    for line in (directory / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            v = line.split()
            cameras[int(v[0])] = {"model": v[1], "width": int(v[2]),  
                                  # params: [fx,fy,cx,cy] for PINHOLE.
                                  "height": int(v[3]), "params": list(map(float, v[4:]))}
            
    lines = iter((directory / "images.txt").read_text(encoding="utf-8").splitlines())
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        
        # Split off the first nine numeric fields and retain the remaining text as the filename.
        v = line.split(maxsplit=9)
        
        # Require ten items: nine numeric pose fields followed by the filename.
        if len(v) != 10:
            raise ValueError("Malformed COLMAP image pose line.")
        
        # Use the filename as the key for matching cameras to the implemented SfM poses.
        name = v[9]
        # Convert the COLMAP quaternion and translation to world-to-camera (R,t).
        pose = quaternion_to_rotation(list(map(float, v[1:5]))), np.array(list(map(float, v[5:8])))
        # Associate IMAGE_ID, the referenced CAMERA_ID, and (R,t) with this filename.
        images[name] = {"image_id": int(v[0]), "camera_id": int(v[8]), "pose": pose}
        # Consume the observation row even when it is empty to preserve the pose/observation parsing order.
        observations = next(lines, None)
        
        # None from next(...,None) means the file ended without an observation row; an empty string is a valid empty row.
        if observations is None:
            raise ValueError("Missing COLMAP image observation line.")
        
    # Read coord. and color from each POINT3D_ID, X,Y,Z, R,G,B, ERROR, and track data row.
    for line in (directory / "points3D.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            v = line.split()
            
            # Skip the point ID and collect world coord. X,Y,Z as floats.
            points.append(list(map(float, v[1:4])))
            # Collect the point's RGB components in the same row order. Values range from 0 to 255.
            colors.append(list(map(int, v[4:7])))
            
    return {"cameras": cameras, "images": images,
            "points": np.array(points, float).reshape(-1, 3),
            "colors": np.array(colors, np.uint8).reshape(-1, 3)}

def compare_cameras(our_poses, model):
    r"""
    Align camera centers with matching filenames by a similarity transform, then compute their differences.
    Input: SfM poses dictionary and the COLMAP model returned by read_model.
    Return: comparison metrics, aligned SfM centers, and COLMAP centers.
    
    C_i = -R_i^T @ t_i, \hat{C}_i = s * R_a @ C_i + t_a,
    d_i = \|\hat{C}_i-C_i^{COLMAP}\|_2,
    RMSE = \sqrt{\frac1N\sum_i d_i^2}.
    Differences are in COLMAP world units; COLMAP is not ground truth.
    """
    
    common = sorted(set(our_poses) & set(model["images"]))
    
    # Require at least three shared camera centers for similarity alignment.
    if len(common) < 3:
        raise ValueError("Need >=3 identical registered filenames. Run COLMAP on the same frames.")
    
    # Collect SfM centers C_i = -R_i^T @ t_i in shared filename order.
    source = np.array([camera_center(our_poses[name]) for name in common])
    
    # Collect COLMAP centers in the same filename order.
    target = np.array([camera_center(model["images"][name]["pose"]) for name in common])
    
    # Fit target_i \approx s * R @ source_i + t by least squares. This R,t is an alignment transform, not camera extrinsics.
    s, R, t = align_similarity(source, target)
    # \hat{C}_i = s * R @ C_i + t
    aligned = s * source @ R.T + t
    
    # d_i = \|\hat{C}_i-C_i^{COLMAP}\|_2, in the COLMAP world units of the alignment target.
    errors = np.linalg.norm(aligned - target, axis=1)
    
    # Return RMSE = \sqrt{\operatorname{mean}(d_i^2)}, median(d_i), and the alignment transform.
    return {"common_frames": common, "alignment_scale": s,
            "alignment_rotation": R.tolist(), "alignment_translation": t.tolist(),
            "camera_center_rmse_baseline_units": float(np.sqrt(np.mean(errors**2))),
            "camera_center_median_baseline_units": float(np.median(errors)),
            "baseline_registered_images": len(model["images"]),
            "baseline_points3D": len(model["points"])}, aligned, target
