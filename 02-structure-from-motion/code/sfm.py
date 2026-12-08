from dataclasses import dataclass, field
from itertools import combinations	
import cv2	
import numpy as np	
from geometry import (triangulate, valid_points, reprojection_errors,	
                      triangulation_angles, estimate_pose_ransac, bundle_adjust, refit_essential)

@dataclass	
# Store a frame image together with its SIFT features.
class Frame:	
    name: str	                    # frame filename
    image: np.ndarray	            # BGR image array with shape (H,W,3).
    xy: np.ndarray	                # Keypoint pixel coord. (u,v), shape (N,2).
    descriptors: np.ndarray | None	# SIFT descriptors, usually with shape (N,128).

@dataclass
# Store candidate matches between two images and their E-RANSAC verification results.
class Match:	
    i: int	                            # Index of the first image in the frames list.
    j: int	                            # Index of the second image in the frames list.
    indices: np.ndarray	                # Keypoint ID pairs with shape (M,2): (keypoint in image i, keypoint in image j).
    verified: np.ndarray	            # E-RANSAC inlier mask for the pairs in indices, shape (M,).
    essential: np.ndarray | None = None	# Estimated pairwise E; multiple candidates may have shape (3k,3); None on estimation failure.

@dataclass
# Current reconstruction state containing registered cameras, tracks, 3D points, and run events.
class Reconstruction:	
    poses: dict = field(default_factory=dict)	    # image_id -> (R,t); world-to-camera pose with R:(3,3), t:(3,).
    tracks: list = field(default_factory=list)	    # tracks[tid] = {image_id:keypoint_id}; linked features presumed to observe the same 3D point.
    points: dict = field(default_factory=dict)	    # track_id -> world point X, shape (3,); coord. reconstructed by triangulation or BA.
    colors: dict = field(default_factory=dict)	    # track_id -> RGB color, shape (3,); used for point cloud visualization and PLY output.
    accepted: dict = field(default_factory=dict)	# track_id -> {image_id:keypoint_id}; observations accepted by the current geometry checks.
    events: list = field(default_factory=list)	    # Record initialization, camera registration, BA, and other run events in execution order.
    ba: dict = field(default_factory=lambda: {"performed": False, "status": "disabled"})	# BA results and termination status; initial performed = False means no BA result has been accepted yet.

def detect_features(name, image, cfg):
    r"""
    Compute keypoints and descriptors using SIFT.

    Input: name: frame filename, image: (H,W,3) BGR array, cfg: SIFT settings.
    Return: a Frame containing SIFT pixel coord. (N,2) and descriptors.
    """

    # Create the SIFT detector. nfeatures specifies the feature retention limit.
    sift = cv2.SIFT_create(nfeatures=cfg.sift_features)

    # Convert BGR to grayscale and compute keypoints and descriptors in matching row order.
    keypoints, descriptors = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)

    # Collect keypoint.pt = (u,v) in an (N,2) float array; retain shape (0,2) when N = 0.
    xy = np.array([k.pt for k in keypoints], dtype=float).reshape(-1, 2)

    # Combine the image, pixel coord., and descriptors in one Frame.
    return Frame(name, image, xy, descriptors)

def match_pair(frames, i, j, K, cfg):
    r"""
    Match SIFT descriptors, then verify 2D-2D correspondences with E-RANSAC.

    Input: frames list, image IDs i,j, fixed K, and cfg.
    Return: Match(i,j,indices,verified,essential); the two columns of indices are the image keypoint indices.

    Find nearest and second-nearest descriptors using L2 distance and apply d_1 < ratio * d_2.
    If several source features choose the same target feature, retain only the match with the smallest distance.
    In normalized camera coord., x_{n,2}^T @ E @ x_{n,1} = 0, where x_n = K^{-1} @ \tilde{x}.
    Use known K to save E and its inlier mask here; recover R,t during initialization.
    """

    # Retrieve the Frame objects for images i,j.
    a, b = frames[i], frames[j]

    # Store candidate correspondences as (source_keypoint_id,target_keypoint_id) pairs.
    indices = []

    # The ratio test requires descriptors and at least two target candidates.
    if a.descriptors is not None and b.descriptors is not None and len(b.descriptors) >= 2:
        # Compare SIFT descriptors using d(d_a,d_b) = \|d_a-d_b\|_2.
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        # Collect descriptor matches that pass the ratio test.
        candidates = []

        # Find the nearest and second-nearest target descriptors for each source descriptor, with k = 2.
        for neighbors in matcher.knnMatch(a.descriptors, b.descriptors, k=2):
            # Accept d_1 < \rho d_2 when the best match is sufficiently closer than the second-best match.
            if len(neighbors) == 2 and neighbors[0].distance < cfg.ratio * neighbors[1].distance:
                # Store the OpenCV DMatch containing the distance and keypoint IDs.
                candidates.append(neighbors[0])

        # Track target keypoint IDs already accepted.
        used = set()
        
        # Process matches in ascending descriptor distance to limit duplicate target matches.
        for m in sorted(candidates, key=lambda m: m.distance):
            # trainIdx is the target feature index; queryIdx is the source feature index. Accept each target at most once.
            if m.trainIdx not in used:
                # Save the row indices in each image's xy/descriptors arrays.
                indices.append((m.queryIdx, m.trainIdx))
                # Mark this target feature as used.
                used.add(m.trainIdx)

    # Create an (N_matches,2) candidate index array, or (0,2) when empty.
    indices = np.array(indices, dtype=int).reshape(-1, 2)
    # Initially mark every match as a geometric outlier.
    
    # mask[r] records the decision for indices[r].
    mask = np.zeros(len(indices), bool)
    
    # Use the calibrated epipolar constraint rather than F because K is known.
    # x_n = K^{-1} @ [u,v,1]^T, x_{n,2}^T @ E @ x_{n,1} = 0, E = [t]_\times @ R.
    # Pass pixels and K to OpenCV, so the threshold is in pixels.
    E = None
    if len(indices) >= max(5, cfg.min_matches):
        E, inliers = cv2.findEssentialMat(
            a.xy[indices[:, 0]], b.xy[indices[:, 1]], K,
            method=cv2.RANSAC, prob=0.999, threshold=cfg.epipolar_px)
        if E is not None and inliers is not None:
            mask = inliers.ravel().astype(bool)
        else:
            E = None   
            
    return Match(i, j, indices, mask, E)

def match_frames(frames, K, cfg):
    r"""
    Match every image pair. This preprocessing step does not register camera poses.

    Input: frames: a list of Frame objects, K: (3,3) fixed intrinsics, cfg: matching settings.
    Return: a list of Match objects for all unordered image pairs.

    For N frames, verify all N(N-1)/2 unordered pairs, not only chronological neighbors.
    Pair verification order differs from camera registration order, which reconstruct determines.
    """

    result = []
    
    # combinations generates each i < j pair once, giving \binom{N}{2} = N(N-1)/2 pairs.
    for i, j in combinations(range(len(frames)), 2):
        # Perform descriptor matching and E-RANSAC for each pair.
        result.append(match_pair(frames, i, j, K, cfg))
    # Return all pairwise results; reconstruction order is determined later.
    return result

def build_tracks(matches):
    r"""
    Link pairwise correspondences into tracks across images.

    Input: a list of Match objects; indices contain keypoint IDs and verified is the E-RANSAC mask.
    Return: tracks = [{image_id:keypoint_id},...], conflicts: the number of rejected links.

    Combine corresponding features from images 1, 2, and 3 into one track.
    For example, combining (i,a) -> (j,b) and (j,b) -> (k,c) yields {i:a,j:b,k:c}.
    
    A track cannot contain two different features from the same image.
    Merge connected components using union-find, rejecting such conflicts before merging.
    A track is not guaranteed to represent one physical 3D point, so later geometry checks are still required.
    """

    # parent stores union-find parents; observations[root] stores the root's {image_id:keypoint_id} mapping.
    parent, observations = {}, {}
    def find(x):
        # Initialize a new observation x = (image_id,keypoint_id) as its own root.
        parent.setdefault(x, x)
        # The initial component contains only this image's feature.
        observations.setdefault(x, {x[0]: x[1]})
        # Follow parents until reaching a root that is its own parent.
        while parent[x] != x:
            # Apply path compression by replacing the parent with the grandparent to shorten later searches.
            parent[x] = parent[parent[x]]
            # Move the current node upward toward the root.
            x = parent[x]
        # Return the representative root of the connected component.
        return x
    
    # Count rejected attempts to merge different features from the same image into one track.
    conflicts = 0
    # Try merging pairs in descending E-RANSAC inlier count.
    for pair in sorted(matches, key=lambda p: int(p.verified.sum()), reverse=True):
        # Use only keypoint correspondences with verified = True.
        for ki, kj in pair.indices[pair.verified]:
            # Find the current representative roots of the two observations.
            a, b = find((pair.i, int(ki))), find((pair.j, int(kj)))
            # No merge is needed if both observations already belong to the same track.
            if a == b:
                continue

            # Find image IDs shared by the two tracks.
            common = observations[a].keys() & observations[b].keys()
            # Reject different keypoints in a shared image, since one track would otherwise contain two observations in that image.
            if any(observations[a][i] != observations[b][i] for i in common):
                # Count the rejected link.
                conflicts += 1
                continue

            # Attach the smaller component to the larger one to limit the union-find tree height.
            if len(observations[a]) < len(observations[b]):
                # Swap the roots so that a represents the larger component.
                a, b = b, a
            # Set the parent of root b to a to join the tracks.
            parent[b] = a
            # Merge b's per-image feature observations into a.
            observations[a].update(observations[b])

    # Find current roots for every node and remove duplicate roots.
    roots = {find(node) for node in list(parent)}
    # Return only components observed in at least two images as tracks.
    tracks = [observations[root] for root in sorted(roots) if len(observations[root]) >= 2]
    return tracks, conflicts

def initialize(frames, matches, K, cfg, requested_pair=None):
    r"""
    Select the candidate pair with the most valid initial 3D points.

    Input: frames, E-verified matches, fixed K, cfg, and optional requested_pair.
    Return: {image_i:(I,0), image_j:(R,t)}.

    Reuse E saved during matching and, when possible, add a candidate refitted to all inliers.
    x_{n,2}^T @ E @ x_{n,1} = 0, E = [t]_\times @ R.
    recoverPose selects R,t from the E pose candidates using positive depth.
    Only the direction of t is recovered, so the initial baseline has arbitrary scale.
    Compare point counts after triangulation, positive-depth, error, and angle checks.
    """

    # Initialize the best pair and pose candidate.
    best = None
    # Evaluate pairs in descending verified match count; select by the number of valid reconstructed points.
    pairs = sorted(matches, key=lambda p: int(p.verified.sum()), reverse=True)

    # If a pair was requested, evaluate only that pair.
    if requested_pair is not None:
        # Retain the unordered pair matching the requested image IDs.
        pairs = [p for p in pairs if (p.i, p.j) == tuple(requested_pair)]
        
    # Recover poses and triangulate points for each candidate pair.
    for pair in pairs:
        # Use only the pair's E-RANSAC inlier indices for initial pose evaluation.
        indices = pair.indices[pair.verified]
        # Skip the pair if it lacks the required number of correspondences.
        if len(indices) < cfg.min_matches:
            continue
        # Select corresponding pixels in the first image using indices[:,0].
        x1 = frames[pair.i].xy[indices[:, 0]]
        # Select pixels in the second image using indices[:,1], in row correspondence with x1.
        x2 = frames[pair.j].xy[indices[:, 1]]
        # Reuse E from matching; x1,x2 already contain only E-RANSAC inliers.
        E = pair.essential
        if E is None:
            continue
        candidates = list(np.asarray(E).reshape(-1, 3, 3))
        # Allow every row of the extracted inlier subset to participate in pose recovery.
        mask = np.ones((len(indices), 1), dtype=np.uint8)
        # Refit to the entire verified subset, so consensus is an (N,) all-True mask.
        consensus = np.ones(len(indices), dtype=bool)
        # Add an E candidate only when there are enough inliers for a nonminimal eight-point refit.
        if consensus.sum() >= 8:
            try:
                # Apply linear eight-point estimation and essential matrix constraints to the full consensus set.
                candidates.append(refit_essential(x1[consensus], x2[consensus], K))
            except (ValueError, np.linalg.LinAlgError):
                pass

        # Compare the geometry reconstructed from each candidate E's R,t.
        for candidate in candidates:
            # recoverPose chooses a pose from the E decomposition candidates using positive depth.
            # Pass an independent mask copy for each candidate because recoverPose updates the cheirality mask.
            _, R, t, recovered = cv2.recoverPose(candidate, x1, x2, K, mask=mask.copy())
            # Use (I,0) for the first camera and (R,t) for the second; t.ravel() converts (3,1) to (3,).
            pose1, pose2 = (np.eye(3), np.zeros(3)), (R, t.ravel())
            # Triangulate initial world points with shape (N,3) from the two-view correspondences and selected poses.
            X = triangulate(x1, x2, K, pose1, pose2)
            # Initialize the valid mask from recoverPose's cheirality result: points must lie in front of the cameras.
            valid = recovered.ravel().astype(bool)
            # Check finite coord., positive depth, the reprojection threshold, and the minimum angle.
            valid &= valid_points(X, [x1, x2], [pose1, pose2], K,
                                  cfg.reprojection_px, cfg.min_angle_deg)
            # Count valid points.
            count = int(valid.sum())
            # Reject the initial reconstruction if too few points are valid.
            if count < cfg.min_initial_points:
                continue

            # Use the larger reprojection error of the two views for each valid point to assess fitting in both views.
            errors = np.maximum(reprojection_errors(X[valid], x1[valid], K, pose1),
                                reprojection_errors(X[valid], x2[valid], K, pose2))
            # score = (count,-median(error)); maximize count first, then prefer smaller median error.
            score = (count, -float(np.median(errors)))
            # Update the best result for the first valid candidate or a better candidate.
            if best is None or score > best[0]:
                # Store the score, both image IDs, and both poses.
                best = (score, pair.i, pair.j, pose1, pose2)
                
    # Fail explicitly if no pair passes the geometry checks.
    if best is None:
        raise ValueError("No reliable initial pair. Inspect matches, K, and parallax.")
    
    # Discard the best pair's score and retrieve its image IDs and poses.
    _, i, j, pose1, pose2 = best
    # Return the first two poses; update_points performs the actual initial triangulation of tracks.
    return {i: pose1, j: pose2}

def update_points(state, frames, K, cfg):
    r"""
    Triangulate new tracks and update observations consistent with the geometry.

    Input: current Reconstruction, frames, fixed K, and cfg.
    Return: None. Update state.points, state.colors, and accepted observations.

    A track needs at least two registered views to generate a 3D point candidate.
    Generate X candidates from view pairs and evaluate support in all registered views.
    Prefer the candidate with the most supporting views, breaking ties by the larger triangulation angle.
    Do not retriangulate existing points. BA changes their positions.
    Keep only observations satisfying e_{ij} <= \tau in accepted[tid].
    """

    # tid is the track list index and also serves as the point ID and BA observation key.
    for tid, track in enumerate(state.tracks):
        # Retain only track views whose camera poses are registered.
        views = [i for i in track if i in state.poses]
        # Skip a single view because it cannot determine depth.
        if len(views) < 2:
            continue

        # Search for a new point candidate only if no point is stored yet.
        if tid not in state.points:
            # Initialize the best triangulation candidate for this track.
            best = None
            # Evaluate every pair of registered views.
            for i, j in combinations(views, 2):
                # Select the same track's feature in each view; double brackets preserve shape (1,2).
                x1, x2 = frames[i].xy[[track[i]]], frames[j].xy[[track[j]]]
                # Retrieve the candidate pair's world-to-camera poses.
                poses = [state.poses[i], state.poses[j]]
                # Recover one X candidate by two-view DLT, with shape (1,3).
                X = triangulate(x1, x2, K, *poses)
                # Reject a candidate that fails positive-depth, error, or angle checks in the pair.
                if not valid_points(X, [x1, x2], poses, K, cfg.reprojection_px,
                                    cfg.min_angle_deg)[0]:
                    continue

                # Reproject X into all registered track views and collect views satisfying e_{vj} <= \tau.
                support = [v for v in views if reprojection_errors(
                    X, frames[v].xy[[track[v]]], K, state.poses[v])[0] <= cfg.reprojection_px]
                # score = (support count,angle); prefer more supporting views, then the larger angle.
                score = (len(support), float(triangulation_angles(X, *poses)[0]))
                # Store the best coord. and support for this track.
                if best is None or score > best[0]:
                    # Use X[0] to convert (1,3) to the (3,) shape stored in state.points.
                    best = score, X[0], support

            # Leave the track without a 3D point if no pair yields a valid candidate.
            if best is None:
                continue

            # Retrieve the selected world point and its supporting views.
            _, X, support = best
            # Store world coord. under the track ID.
            state.points[tid] = X
            # Choose a representative observed image for the point's visualization color.
            i = support[0]
            # Round the feature's (u,v) to the nearest integer pixel.
            x, y = np.rint(frames[i].xy[track[i]]).astype(int)
            # Read image dimensions to bound color sampling indices.
            h, w = frames[i].image.shape[:2]
            # image[y,x] is BGR; use ::-1 for RGB. clip prevents sampling outside image bounds.
            state.colors[tid] = frames[i].image[np.clip(y, 0, h-1), np.clip(x, 0, w-1), ::-1]
        
        # Convert the stored (3,) point to (1,3) for reprojection.
        X = state.points[tid][None]
        # Reevaluate all registered views and retain only {image_id:keypoint_id} observations supporting the current X.
        state.accepted[tid] = {v: track[v] for v in views if reprojection_errors(
            X, frames[v].xy[[track[v]]], K, state.poses[v])[0] <= cfg.reprojection_px}

def correspondences(state, frames, image_id):
    r"""
    Return corresponding track IDs, world points (N,3), and pixels (N,2) for an unregistered image.

    Input: state: Reconstruction, frames: a list of Frame objects, image_id: index of the unregistered image.
    Return: ids: track IDs, X: (N,3) world coord., xy: (N,2) pixel coord., with corresponding rows.
    """

    # Select track IDs with both an existing 3D point and a 2D observation in the candidate image.
    ids = [tid for tid, track in enumerate(state.tracks)
           if tid in state.points and image_id in track]
    # Collect existing world points in ids order to form (N,3).
    X = np.array([state.points[tid] for tid in ids], float).reshape(-1, 3)
    # Collect candidate image features in the same ids order to form (N,2), with rows corresponding to X.
    xy = np.array([frames[image_id].xy[state.tracks[tid][image_id]] for tid in ids], float).reshape(-1, 2)
    # Return IDs, 3D points, and 2D pixels; these differ from the 2D-2D correspondences used for E estimation.
    return ids, X, xy

def reconstruct(frames, matches, K, cfg, requested_pair=None, two_view=False,
                prepared_tracks=None):
    r"""
    Run the incremental SfM control flow.

    Input: frames, pairwise matches, K, cfg, and optional initial pair/prepared tracks.
    Return: Reconstruction(poses,points,tracks,accepted,events,BA info).

    1. Recover the initial pair's R,t from E and triangulate initial points.
    2. Try unregistered images with the most existing 3D-2D correspondences first.
    3. Estimate new R,t with DLT RANSAC and triangulate new tracks.
    4. Perform local BA after each camera registration and final global BA after reconstruction.

    Camera registration order may differ from capture time order.
    """

    # Reuse prepared tracks if supplied; otherwise merge pairwise matches.
    tracks, conflicts = build_tracks(matches) if prepared_tracks is None else prepared_tracks
    # Create a Reconstruction with empty poses, points, and accepted observations, and attach tracks.
    state = Reconstruction(tracks=tracks)
    # Select the initial pair's R,t; the first camera defines the world frame.
    state.poses = initialize(frames, matches, K, cfg, requested_pair)
    # Preserve the first two camera IDs as BA gauge anchors.
    anchors = list(state.poses)
    # Use the registered poses to update new points and accepted observations.
    update_points(state, frames, K, cfg)
    
    # Require enough actual initial points after track-level multi-view checks.
    if len(state.points) < cfg.min_initial_points:
        raise ValueError("Too few initial points remain after track consistency checks.")
    
    # Record the stage and registration result or failure reason in events.
    state.events.append({"stage": "initialize", "images": sorted(state.poses),
                         "points": len(state.points), "track_conflicts": conflicts})
    
    def refine_model(reason):
        # Convert accepted keypoint IDs to observed (u,v) pixels. Keep this observation set fixed during one BA solve.
        observations = {tid: {i: frames[i].xy[kp] for i, kp in obs.items()}
                        for tid, obs in state.accepted.items()}
        # Joint BA returns camera poses and points together; update both in the same state.
        state.poses, state.points, state.ba = bundle_adjust(
            state.poses, state.points, observations, K, anchors, cfg.ba_iterations)
        # Record final global BA solver information and the refinement reason.
        state.events.append({"stage": "bundle_adjustment", "reason": reason, **state.ba})
        # Check whether the proposed geometry was accepted and print the initial and final RMSE.
        if state.ba["performed"]:
            print(f"BA (joint SciPy, {reason}): {state.ba['initial_rmse_px']:.4f} -> "
                  f"{state.ba['final_rmse_px']:.4f} px; {state.ba['status']}", flush=True)
        else:
            print(f"BA skipped: {state.ba['status']}", flush=True)

    def refine_local_model(image_id):
        # Select local neighbors by the number of accepted points shared with the new camera.
        shared = {i:0 for i in state.poses if i != image_id}
        for obs in state.accepted.values():
            if image_id in obs:
                for i in obs:
                    if i in shared:
                        shared[i] += 1
        neighbors = sorted(shared, key=lambda i: (-shared[i], i))
        local = {image_id} | set([i for i in neighbors if shared[i] > 0][:cfg.local_ba_cameras-1])
        # Keep the initial two cameras fixed during local BA and refine only points linked to selected cameras.
        variable = local-set(anchors)
        observations = {tid:{i:frames[i].xy[kp] for i,kp in obs.items()}
                        for tid,obs in state.accepted.items()
                        if tid in state.points and len(obs)>=2 and set(obs)&variable}
        if not observations:
            return
        # Include all observations of selected points; fix boundary camera poses outside the local window.
        camera_ids = set().union(*(set(obs) for obs in observations.values()))
        poses = {i:state.poses[i] for i in sorted(camera_ids)}
        points = {tid:state.points[tid] for tid in observations}
        boundary = camera_ids-variable
        # Use a fixed boundary pose as the anchor; without a fixed baseline, constrain scale with one component of a second pose.
        a = anchors[0] if anchors[0] in boundary else min(boundary or (camera_ids-{image_id}))
        variable.discard(a)
        center = -poses[a][0].T @ poses[a][1]
        distance = {i:np.linalg.norm(-poses[i][0].T @ poses[i][1]-center) for i in camera_ids if i != a}
        fixed = [i for i in camera_ids-variable if i != a and distance[i]>1e-8]
        b = max(fixed or list(distance), key=lambda i: (distance[i], -i))
        # Reuse joint BA while allowing only variable cameras to change.
        poses, points, info = bundle_adjust(poses, points, observations, K, [a,b],
                                            cfg.local_ba_iterations, variable_cameras=variable)
        state.poses.update(poses)
        state.points.update(points)
        state.events.append({"stage":"bundle_adjustment", "reason":"local", "image":image_id,
                             "local_images":sorted(local), **info})
        if info["performed"]:
            print(f"Local BA image {image_id}: {info['initial_rmse_px']:.4f} -> "
                  f"{info['final_rmse_px']:.4f} px", flush=True)
            # Recheck accepted observations and update newly reconstructable tracks using the refined geometry.
            update_points(state, frames, K, cfg)

    # Create a seeded random generator for reproducible DLT RANSAC sampling.
    rng = np.random.default_rng(cfg.seed)
    # Expand the reconstruction while cameras remain unregistered unless two_view was requested.
    while not two_view and len(state.poses) < len(frames):
        # Collect unregistered images' 3D-2D correspondences to the current model.
        candidates = []
        # Inspect every input image ID; this loop itself does not determine registration order.
        for i in range(len(frames)):
            # Do not repeat PnP for registered cameras.
            if i not in state.poses:
                # Retrieve correspondences between existing points and candidate image pixels.
                ids, X, xy = correspondences(state, frames, i)
                # Store the correspondence count to try cameras with more model connections first.
                candidates.append((len(ids), i, X, xy))

        # Track whether registration succeeds in this pas
        progress = False
        # Try candidates in descending correspondence count, breaking ties by smaller image ID.
        for count, i, X, xy in sorted(candidates, key=lambda v: (-v[0], v[1])):
            # Skip images lacking the minimum support required for registration to the current model.
            if count < cfg.min_registration_inliers:
                # Record the stage and registration result or failure reason in events.
                state.events.append({"stage": "skip", "image": i, "reason": "insufficient_3D_2D", "count": count})
                continue

            # Estimate R,t in the existing world frame using calibrated DLT and six-point RANSAC.
            pose, inliers = estimate_pose_ransac(X, xy, K, cfg.reprojection_px,
                                                 cfg.pose_iterations, rng)
            # Try the next image if pose estimation fails or there are too few inliers.
            if pose is None or inliers.sum() < cfg.min_registration_inliers:
                # Record the stage and registration result or failure reason in events.
                state.events.append({"stage": "skip", "image": i, "reason": "pose_RANSAC_failed", "count": int(inliers.sum())})
                continue

            # Add the accepted camera pose to the model.
            state.poses[i] = pose
            # Use the registered poses to update new points and accepted observations.
            update_points(state, frames, K, cfg)
            # Record the stage and registration result or failure reason in events.
            state.events.append({"stage": "register", "image": i,
                                 "inliers": int(inliers.sum()), "points": len(state.points)})
            print(f"Registered image {i}: {inliers.sum()} inliers, {len(state.points)} points", flush=True)
   
            # Refine the new camera and nearby geometry before recomputing registration candidates.
            if cfg.bundle_adjustment:
                refine_local_model(i)
            progress = True
            break

        # If all candidates fail, stop registration and refine the complete model with final global BA.
        if not progress:
            break

    if cfg.bundle_adjustment:
        refine_model("final")
    # Return the final poses, points, accepted observations, events, and BA information.
    return state

def reconstruction_metrics(state, frames, K):
    r"""
    Compute reprojection RMSE and median error over accepted observations.

    Input: state: Reconstruction, frames: a list of Frame objects, K: (3,3) fixed intrinsics.
    Return: a dictionary containing registered camera, point, and accepted observation counts, reprojection errors, and BA information.

    M = |\mathcal{O}|,
    RMSE = \sqrt{\frac1M\sum_{(i,j)\in\mathcal{O}}(\Delta u_{ij}^2 + \Delta v_{ij}^2)}.
    \mathcal{O} is the accepted observation set; i is the image ID and j is the 3D point ID.

    Divide by the number of 2D observations M, not the number of residual components 2M.
    The median is taken over per-observation Euclidean errors.
    Errors are in pixels; low values alone do not guarantee accurate 3D geometry.
    """

    # Collect each accepted observation's 2D Euclidean error.
    errors = []
    # Iterate over the image observations currently supporting each 3D point.
    for tid, accepted in state.accepted.items():
        # Retrieve the image ID and its feature index.
        for i, kp in accepted.items():
            # Compute e_{ij} = \|\pi(K @ (R_i @ X_j + t_i))-x_{ij}\|_2. [None] and [[kp]] preserve array shapes for N = 1.
            errors.append(float(reprojection_errors(state.points[tid][None],
                frames[i].xy[[kp]], K, state.poses[i])[0]))
            
    # Convert M observation errors to an (M,) float array.
    errors = np.asarray(errors)
    # Record camera count, point count, M, \sqrt{\operatorname{mean}(e^2)}, and median(e).
    return {"input_images": len(frames), "registered_images": len(state.poses),
            "points3D": len(state.points), "accepted_observations": len(errors),
            "reprojection_rmse_px": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
            "reprojection_median_px": float(np.median(errors)) if len(errors) else None,
            "unregistered_images": [i for i in range(len(frames)) if i not in state.poses],
            "bundle_adjustment": state.ba["performed"], "ba": state.ba}
