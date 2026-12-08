import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import time

def homogeneous(x):
    r"""Append a last component of 1 to express Euclidean coord. as homogeneous coord.

    Input:
        x: (N,d) coord. array; usually d = 2 for image coord. and d = 3 for world coord.
    Return:
        (N,d + 1) homogeneous coord. array, with one point per row.
    """
    
    x = np.asarray(x, dtype=float)
    # Construct \tilde{X} = [X\ \mathbf{1}]; np.ones(N) supplies the last homogeneous component.
    return np.column_stack((x, np.ones(len(x))))

def normalize_pixels(x, K):
    r"""Apply K^{-1} to image coord. to obtain normalized camera coord.

    Input:
        x: (N,2) image coord. (u,v), in pixels.
        K: (3,3) intrinsic matrix.
    Return:
        (N,2) normalized camera coord. (u_n,v_n), dimensionless.

    This normalization removes the camera intrinsic parameters.
    """
    
    # q_j = K^{-1} @ \tilde{x}_j. For coord. stored as rows, compute \tilde{x} @ K^{-T}.
    # The column-vector expression q_j = K^{-1} @ [u,v,1]^T becomes x_h @ K^{-T} for row arrays.
    # With skew = 0, q_j = [(u-c_x)/f_x, (v-c_y)/f_y, 1]^T.
    q = homogeneous(x) @ np.linalg.inv(K).T
    # Divide by q_{j3} to set the last component to 1; q[:,:2]/q[:,2:3] broadcasts an (N,1) denominator.
    return q[:, :2] / q[:, 2:3]


def refit_essential(x1, x2, K):
    r"""Refit the essential matrix E using correspondences selected by E-RANSAC.

    Input:
        x1,x2: corresponding (N,2) image points in the same order, in pixels; N >= 8.
        K: (3,3) intrinsic matrix shared by both images.
    Return:
        E: (3,3) essential matrix estimated for normalized camera homogeneous coord.
        to approximately satisfy x_2^T @ E @ x_1 = 0.

    Apply K^{-1}, perform Hartley conditioning, and solve the linear eight-point system.
    Undo conditioning, then constrain the singular values to (s,s,0).
    The overall scale of E is undetermined. This linear estimate and singular-value constraint
    do not directly minimize reprojection error in image coord.
    """
    
    # The linear eight-point system requires at least eight correspondences in matching order.
    if len(x1) < 8 or len(x1) != len(x2):
        raise ValueError("Essential refitting needs eight corresponding points.")
    
    normalized, transforms = [], []
    
    # First apply K^{-1}.
    for x in (normalize_pixels(x1, K), normalize_pixels(x2, K)):
        # \bar{x} = \frac{1}{N}\sum_j x_j; averaging along axis = 0 gives the mean of each x/y component.
        center = x.mean(axis=0)
        
        # d = \frac{1}{N}\sum_j\|x_j-\bar{x}\|_2; axis = 1 computes each point's 2D norm.
        spread = np.mean(np.linalg.norm(x-center, axis=1))
        
        # If d \approx 0, coincident points cannot provide independent constraints on E.
        if spread <= 1e-12:
            raise ValueError("Coincident image points cannot constrain E.")
        
        # Set s = \sqrt{2}/d so that the transformed mean distance from the center is \sqrt{2}.
        scale = np.sqrt(2.) / spread
        
        # T = \begin{bmatrix}s&0&-s\bar{x}\\0&s&-s\bar{y}\\0&0&1\end{bmatrix}; T @ \tilde{x} = [s(x-\bar{x}),s(y-\bar{y}),1]^T.
        T = np.array([[scale, 0, -scale*center[0]],
                      [0, scale, -scale*center[1]], [0, 0, 1.]])
        
        # The row-array coord. transform is \tilde{x}^T @ T^T, producing shape (N,3).
        normalized.append(homogeneous(x) @ T.T)
        # Save T_i to later restore E to the original normalized camera coord.
        transforms.append(T)
        
    # a and b contain the first and second images' conditioned homogeneous coord., each with shape (N,3).
    a, b = normalized
    
    # Express b_j^T @ E_c @ a_j = 0 using row-major e = [E_{11},E_{12},\ldots,E_{33}]^T.
    # Each coefficient row is [b_xa_x,b_xa_y,b_x,b_ya_x,b_ya_y,b_y,a_x,a_y,1].
    # einsum("ni,nj->nij") computes the outer product b_j @ a_j^T for each point, then reshapes it to (N,9).
    r"""
    Expanding b_j^T @ E_c @ a_j = 0 in the entries of E_c gives
    b_x(E11*a_x + E12*a_y + E13)
    + b_y(E21*a_x + E22*a_y + E23) + E31*a_x + E32*a_y + E33 = 0.
    These coefficients form one row of A; e contains the entries of E_c in the same row-major order.
    """
    A = np.einsum("ni,nj->nij", b, a).reshape(-1, 9)
    
    # Decompose A = U @ \Sigma @ V^T using SVD. With exactly eight rows, full_matrices = True also yields the ninth null vector.
    r"""
    Exclude the zero vector by minimizing ||A @ e|| subject to ||e|| = 1.
    If A = U @ \Sigma @ V^T and e = V @ z,
    ||A @ e||^2 = sum(sigma_k^2 * z_k^2), so select the direction of the smallest singular value.
    With exactly eight rows, the ninth right singular vector spans the null space.
    """
    _, s, Vt = np.linalg.svd(A, full_matrices=len(A) < 9)
    
    # Require rank 8 after excluding the solution scale: check the last singular value for eight rows, or the second-last for nine or more.
    if s[-1 if len(A) == 8 else -2] < 1e-10*s[0]:
        raise ValueError("Degenerate essential refit.")
    
    # Since (T_2 @ x_2)^T @ E_c @ (T_1 @ x_1) = 0, undo conditioning with E = T_2^T @ E_c @ T_1.
    E = transforms[1].T @ Vt[-1].reshape(3, 3) @ transforms[0]
    
    # Decompose E = U @ \Sigma @ V^T using SVD. The diagonal entries of \Sigma are the singular values.
    U, singular, Vt = np.linalg.svd(E)
    
    # Set \bar{\sigma} = (\sigma_1 + \sigma_2)/2 to make the two nonzero singular values equal.
    value = (singular[0]+singular[1])/2
    
    # E_valid = U @ diag(s_bar,s_bar,0) @ V^T enforces the essential matrix constraints.
    return U @ np.diag([value, value, 0.]) @ Vt

def camera_center(pose):
    r"""Compute the camera center in world coord. from a world-to-camera pose.

    Input:
        pose: (R,t), where R is a (3,3) rotation matrix and t is a (3,) translation vector.
        The transform is X_c = R @ X_w + t.
    Return:
        C: (3,) camera center in world coord., in the same units as t.
        Monocular reconstruction generally does not determine absolute scale.
    """
    
    # Retrieve rotation and translation, which define the world-to-camera transform.
    R, t = pose
    # R @ C + t = 0 \Rightarrow C = -R^T @ t. Finding the camera center requires rotation, not just negating t.
    return -R.T @ t

def project(X, K, pose):
    r"""Project world coord. to image coord. using a distortion-free pinhole model.

    Input:
        X: (N,3) world coord.
        K: (3,3) intrinsic matrix.
        pose: world-to-camera (R,t). R: (3,3), t: (3,).
    Return:
        xy: (N,2) reprojected image coord., in pixels.
        depth: (N,) camera-space Z components, in the same units as X and t.

    This function does not check depth or finiteness. A zero denominator
    may leave inf or NaN in xy; later functions check validity.
    """
    
    # Retrieve extrinsics for X_c = R @ X_w + t.
    R, t = pose
    # Compute (R @ X_j)^T = X_j^T @ R^T per row and broadcast t across all rows.
    camera = np.asarray(X) @ R.T + t
    
    # q_j = K @ X_{c,j}; for row arrays, compute camera @ K.T. q contains (N,3) homogeneous pixel coord.
    q = camera @ K.T
    
    # Suppress only division warnings, such as those caused by Z = 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        # \hat{u} = q_1/q_3, \hat{v} = q_2/q_3. With skew = 0, \hat{u} = f_xX_c/Z_c + c_x, \hat{v} = f_yY_c/Z_c + c_y.
        xy = q[:, :2] / q[:, 2:3]
        
    return xy, camera[:, 2]

def reprojection_errors(X, xy, K, pose):
    r"""Compute Euclidean distances between detected and reprojected image coord.

    Input:
        X: (N,3) world coord.
        xy: (N,2) detected image coord. in the same point order as X, in pixels.
        K: (3,3) intrinsic matrix.
        pose: world-to-camera (R,t). R: (3,3), t: (3,).
    Return:
        error: (N,) per-correspondence reprojection errors, in pixels.
        Set the error to inf if it is nonfinite or camera depth is at most 1e-8.
    """
    
    # Compute predicted = \hat{x}_j and depth = Z_{c,j} using the current R,t,K.
    predicted, depth = project(X, K, pose)
    
    # e_j = \sqrt{(\hat{u}_j-u_j)^2 + (\hat{v}_j-v_j)^2}; axis = 1 combines each point's two components.
    error = np.linalg.norm(predicted - xy, axis=1)
    
    # Set e_j = \infty for nonfinite error or Z_c <= 1e-8 so the threshold check fails.
    error[~np.isfinite(error) | (depth <= 1e-8)] = np.inf
    
    return error

def triangulate(x1, x2, K, pose1, pose2):
    r"""Recover world coord. by DLT using normalized camera coord. from two views.

    Input:
        x1,x2: corresponding (N,2) image points in the same order, in pixels.
        K: (3,3) intrinsic matrix shared by both images.
        pose1,pose2: world-to-camera (R,t) for each view, with R:(3,3), t:(3,).
    Return:
        result: (N,3) reconstructed world coord.; scale follows the input pose translations.
        A row remains NaN if the last homogeneous solution component W is too small.

    Apply K^{-1} to obtain normalized camera coord.
    Do not perform additional Hartley conditioning or reprojection error optimization here.
    valid_points checks positive depth, reprojection error, and related conditions.
    """
    
    # Apply K^{-1} to both pixel arrays to obtain (u_n,v_n).
    q1, q2 = normalize_pixels(x1, K), normalize_pixels(x2, K)
    
    # np.column_stack((R,t)) constructs (3,4) P = [R | t]; K has already been removed in q1/q2.
    P1, P2 = [np.column_stack(pose) for pose in (pose1, pose2)]
    
    # Initialize the (N,3) output to NaN, which remains for unrecoverable points.
    result = np.full((len(q1), 3), np.nan)
    
    # Retrieve the two normalized observations with matching indices for one point.
    for k, ((u1, v1), (u2, v2)) in enumerate(zip(q1, q2)):
        # Rearranging u_i = (p_{i1}^T @ X_h)/(p_{i3}^T @ X_h) gives (u_i p_{i3}^T-p_{i1}^T) @ X_h = 0.
        # Build A\in\mathbb{R}^{4\times4} from the four rows contributed by the two views.
        r"""
        In normalized camera coord., P_i = [R_i | t_i].
        Rearranging u_i = (p_i1^T @ X_h) / (p_i3^T @ X_h) gives
        (u_i*p_i3^T - p_i1^T) @ X_h = 0; derive the v_i equation in the same way.
        Stack the four equations from two views to form the (4,4) matrix A.
        """
        A = np.array([u1 * P1[2] - P1[0], v1 * P1[2] - P1[1],
                      u2 * P2[2] - P2[0], v2 * P2[2] - P2[1]])
        
        # Decompose A = U @ \Sigma @ V^T using SVD. The right singular vector for the smallest singular value gives the solution.
        _, _, Vt = np.linalg.svd(A)
        
        # Interpret Vt[-1], the last right singular vector, as [X_h,Y_h,Z_h,W]^T.
        Xh = Vt[-1]
        
        # Avoid division if |W| is near zero, indicating a numerically unstable solution.
        if abs(Xh[3]) > 1e-12:
            # Convert homogeneous to Euclidean coord. with X_w = [X_h/W,Y_h/W,Z_h/W]^T.
            result[k] = Xh[:3] / Xh[3]
            
    return result

def triangulation_angles(X, pose1, pose2):
    r"""Compute the angle between rays from two camera centers to reconstructed points.

    Input:
        X: (N,3) world coord.
        pose1,pose2: world-to-camera (R,t) for each view, with R:(3,3), t:(3,).
    Return:
        (N,) triangulation angles, in degrees.
        An undefined angle, such as a point coinciding with a camera center, may yield NaN.

    A small angle indicates nearly parallel rays and potentially unstable depth estimation.
    """
    
    # a_j = X_j-C_1, b_j = X_j-C_2 are world-space vectors from the camera centers to the point.
    a, b = X - camera_center(pose1), X - camera_center(pose2)
    
    # Compute the denominator \|a_j\|_2 \|b_j\|_2 for each point, producing shape (N,).
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    
    # A point at a camera center may give a zero denominator. Suppress warnings; later masking rejects invalid angles.
    with np.errstate(divide="ignore", invalid="ignore"):
        # \cos\theta_j = (a_j^T @ b_j)/(\|a_j\|\|b_j\|); np.sum(a*b,axis = 1) computes per-point dot products.
        cosine = np.sum(a * b, axis=1) / denominator
        
    # Clip cosine to [-1,1] against rounding error, then convert arccos radians to degrees.
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))

def valid_points(X, observations, poses, K, max_error, min_angle):
    r"""Apply depth, reprojection error, and angle conditions to triangulated points.

    Input:
        X: (N,3) world coord.
        observations: a list of per-view (N,2) image coord. arrays, in pixels.
        poses: world-to-camera (R,t) list in the same order as observations.
            Require at least two poses; every array uses the same point order as X.
        K: (3,3) intrinsic matrix shared by all views.
        max_error: maximum allowed reprojection error, in pixels.
        min_angle: minimum triangulation angle between the first two views, in degrees.
    Return:
        valid: (N,) boolean mask. A point is True only if its world coord. are finite,
        depth > 1e-8 and error <= max_error in every supplied view,
        and angle >= min_angle in the first two views.
    """
    
    # Initialize valid[j] = True only when all three components of X_j are finite.
    valid = np.isfinite(X).all(axis=1)
    
    for xy, pose in zip(observations, poses):
        # valid_j <- valid_j AND (e_{ij} <= \tau), including the depth check inside reprojection_errors.
        valid &= reprojection_errors(X, xy, K, pose) <= max_error
        
    # valid_j <- valid_j AND (\theta_j >= \theta_{min}) to limit depth instability from low parallax.
    valid &= triangulation_angles(X, poses[0], poses[1]) >= min_angle
    
    return valid

def estimate_pose_dlt(X, xy, K):
    r"""Estimate a world-to-camera pose using calibrated 3D-2D DLT.

    Input:
        X: (N,3) world coord.; N >= 6. Reject nearly planar point configurations.
        xy: (N,2) image coord. in the same point order as X, in pixels.
        K: (3,3) intrinsic matrix.
    Return:
        (R,t): world-to-camera pose. R: (3,3), t: (3,).
        X_c = R @ X_w + t; t has the same units as X.

    A general (3,4) projection matrix has 11 degrees of freedom up to scale,
    so at least six correspondences are required. Constrain the estimated 3x3 block to a rotation,
    then refit t by linear least squares with R fixed.
    """
    
    # Keep X in world coord. and normalize only the pixels using K^{-1}.
    X, xy = np.asarray(X), normalize_pixels(xy, K)
    
    # A general (3,4) homogeneous P has 11 DoF; 2n >= 11 requires at least six points.
    if len(X) < 6:
        raise ValueError("DLT pose estimation requires at least six points.")
    
    # \bar{X} = \frac1N\sum_j X_j: 3D centroid, shape (3,).
    center = X.mean(axis=0)
    
    # X_j-\bar{X} is the centered (N,3) array with translation removed.
    centered = X - center
    
    # Decompose centered = U @ \Sigma @ V^T using SVD, computing only singular values to assess directional point spread.
    singular = np.linalg.svd(centered, compute_uv=False)
    
    # Reject a nearly planar sample if \sigma_{min} <= 10^{-4}\sigma_{max}.
    if singular[-1] <= 1e-4 * singular[0]:
        raise ValueError("The 3D sample is planar or poorly conditioned.")
    
    # s = \sqrt{3}/(\frac{1}{N}\sum_j\|X_j-\bar{X}\|_2) sets the mean radius to \sqrt{3}.
    scale = np.sqrt(3) / np.mean(np.linalg.norm(centered, axis=1))
    
    # Initialize the 3D homogeneous transform T\in\mathbb{R}^{4\times4} as the identity.
    T = np.eye(4)
    
    # Set T's 3x3 block to sI to scale all three coord. components equally.
    T[:3, :3] *= scale
    
    # Set T's translation to -s\bar{X}, giving T @ X_h = [s(X-\bar{X}),1]^T.
    T[:3, 3] = -scale * center
    
    # Each row of Q is conditioned world homogeneous coord. \tilde{Q}_j^T = [s(X_j-\bar{X})^T,1].
    Q = homogeneous(centered * scale)
    
    # A\in\mathbb{R}^{2N\times12}; solve for P's row-major entries p = [p_1^T,p_2^T,p_3^T]^T.
    r"""
    Let Q_j = [X',Y',Z',1]^T and stack the entries of P_c into p in row-major order.
    The u equation has coefficients [X',Y',Z',1,0,0,0,0,-u*X',-u*Y',-u*Z',-u].
    The v equation has coefficients [0,0,0,0,X',Y',Z',1,-v*X',-v*Y',-v*Z',-v].
    Stack these rows alternately to obtain A @ p = 0.
    """
    A = np.zeros((2 * len(X), 12))
    
    # u_j equation: [Q_j^T,0,-u_jQ_j^T] @ p = 0; v_j equation: [0,Q_j^T,-v_jQ_j^T] @ p = 0.
    # 0::2 selects even rows (u equations); 1::2 selects odd rows (v equations). Each row block has length 4.
    A[0::2, :4], A[1::2, 4:8] = Q, Q
    
    # Place -u_jQ_j^T and -v_jQ_j^T in the last four columns to represent the perspective denominator terms.
    A[0::2, 8:], A[1::2, 8:] = -xy[:, 0:1] * Q, -xy[:, 1:2] * Q
    
    # Decompose A = U @ \Sigma @ V^T using SVD; recover p from the right singular vector for the smallest singular value.
    _, s, Vt = np.linalg.svd(A, full_matrices=False)
    
    # Require rank 11 up to solution scale; reject a sample with a very small second-last singular value.
    if s[-2] < 1e-10 * s[0]:
        raise ValueError("Degenerate DLT design matrix.")
    
    # P_c = reshape(Vt[-1],3,4), Q_h = T @ X_h, so P = P_c @ T in the original world coord.
    # Since Q_j = T @ X_h, x_n ~ P_c @ T @ X_h. Restoring the original coord. requires T, not T^{-1}.
    P = Vt[-1].reshape(3, 4) @ T
    
    # P and -P describe the same homogeneous projection; choose the sign giving a positive determinant for the 3x3 block.
    if np.linalg.det(P[:, :3]) < 0:
        # Negate all of P. Projected pixels stay unchanged because both numerator and denominator change sign.
        P = -P
        
    # Decompose M = U @ \Sigma @ V^T using SVD; M = P[:,:3] may not be an exact scaled rotation.
    U, s, Vt = np.linalg.svd(P[:, :3])
    
    # R = U @ diag(1,1,det(U @ V^T)) @ V^T gives the nearest rotation with R^T @ R = I and \det(R) = 1.
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    
    # Compute Y_j = R @ X_j. After constraining R, do not use the last column of the old P directly as t.
    rotated = X @ R.T
    
    # Build the fixed-R translation system B @ t = b, with B:(2N,3).
    r"""
    With Y_j = R @ X_j, u_j = (Y_jx + t_x)/(Y_jz + t_z).
    Thus t_x-u_j*t_z = u_j*Y_jz-Y_jx; derive the v equation in the same way.
    Stack coefficient rows [1,0,-u_j] and [0,1,-v_j] to form B @ t = rhs.
    """
    B = np.zeros((2*len(X), 3))
    
    # The coefficient of t_x in the u equation and of t_y in the v equation is 1.
    B[0::2, 0] = 1.; B[1::2, 1] = 1.
    
    # u equation: t_x-u_jt_z = u_jY_{jz}-Y_{jx}; v equation: t_y-v_jt_z = v_jY_{jz}-Y_{jy}.
    # Thus each row's t_z coefficient is -u_j or -v_j.
    B[0::2, 2] = -xy[:, 0]; B[1::2, 2] = -xy[:, 1]
    
    # Allocate the right-hand side array b\in\mathbb{R}^{2N}.
    rhs = np.empty(2*len(X))
    # b_{2j} = u_jY_{jz}-Y_{jx}, the right-hand side for the normalized u observation.
    rhs[0::2] = xy[:, 0]*rotated[:, 2]-rotated[:, 0]
    # b_{2j + 1} = v_jY_{jz}-Y_{jy}, the right-hand side for the normalized v observation.
    rhs[1::2] = xy[:, 1]*rotated[:, 2]-rotated[:, 1]
    
    # t = \arg\min_t\|B @ t-b\|_2^2; np.linalg.lstsq solves this linear least-squares problem.
    t = np.linalg.lstsq(B, rhs, rcond=None)[0]

    return R, t

def estimate_pose_ransac(X, xy, K, threshold, iterations, rng):
    r"""
    Run a fixed number of six-point DLT RANSAC iterations, then perform one inlier refit.

    Input:
        X: (N,3) world coord., xy: (N,2) corresponding pixel coord., in matching row order.
        K: (3,3) fixed intrinsic matrix, threshold: inlier reprojection error threshold (pixels).
        iterations: number of RANSAC hypothesis attempts, rng: NumPy random generator.
    Return:
        best_pose: world-to-camera (R,t), with R:(3,3), t:(3,); None if no hypothesis is valid.
        best_mask: (N,) boolean mask marking inliers among all correspondences for the selected pose.
    """
    
    # With fewer than six correspondences, return None and an all-False mask because DLT cannot form a hypothesis.
    if len(X) < 6:
        return None, np.zeros(len(X), dtype=bool)
    
    # Preserve the current hypothesis pose, inlier mask, and cost together.
    best_pose, best_mask, best_cost = None, np.zeros(len(X), bool), np.inf
    
    # Try hypotheses for the fixed number of iterations.
    # Do not use adaptive RANSAC to reduce the iteration count based on the inlier ratio.
    for _ in range(iterations):
        # Uniformly sample six distinct indices from N correspondences.
        sample = rng.choice(len(X), 6, replace=False)
        
        # Handle DLT failures caused by planar or degenerate samples.
        try:
            # Estimate a hypothesis (R,t) using DLT on the sample alone.
            pose = estimate_pose_dlt(X[sample], xy[sample], K)
        # Reject only this hypothesis for a degenerate sample or SVD/least-squares failure; do not stop the entire run.
        except (ValueError, np.linalg.LinAlgError):
            continue
        
        # Evaluate the sampled pose on all N correspondences.
        r"""
        \hat{x}_j = \pi(K @ (R @ X_j + t)), e_j = \|\hat{x}_j-x_j\|_2.
        An incorrect pose may fit its six sampled points well, so evaluate support over all correspondences.
        reprojection_errors assigns \infty to observations failing the positive-depth check.
        """
        error = reprojection_errors(X, xy, K, pose)
        
        # Build a boolean mask for \mathcal{I} = \{j:e_j <= \tau\}.
        mask = error <= threshold
        
        # Compute the median inlier error, or \infty when no inliers exist.
        cost = np.median(error[mask]) if mask.any() else np.inf
        
        # Compare score = (|\mathcal{I}|,-median(e_j)) lexicographically.
        # Prioritize inlier count, then prefer the pose with smaller median error.
        if (mask.sum(), -cost) > (best_mask.sum(), -best_cost):
            # Preserve the current hypothesis pose, inlier mask, and cost together.
            best_pose, best_mask, best_cost = pose, mask, cost
            
    # If at least six best inliers remain, attempt one DLT refit using all of them.
    # Recompute the mask and score over all correspondences; accept the refit only if its score is no worse.
    if best_mask.sum() >= 6:
        
        # Handle DLT failures caused by planar or degenerate samples.
        try:
            # Refit the DLT pose to all current best inliers rather than a six-point sample.
            pose = estimate_pose_dlt(X[best_mask], xy[best_mask], K)
        except (ValueError, np.linalg.LinAlgError):
            return best_pose, best_mask
        
        # Evaluate the hypothesis on all N correspondences to compute e_j = \|\hat{x}_j-x_j\|_2.
        error = reprojection_errors(X, xy, K, pose)
        
        # Build a boolean mask for \mathcal{I} = \{j:e_j <= \tau\}.
        mask = error <= threshold
        
        # Compute the median inlier error, or \infty when no inliers exist.
        cost = np.median(error[mask]) if mask.any() else np.inf
        
        # Maximize inlier count first; compare -cost to prefer smaller cost when counts tie.
        if (mask.sum(), -cost) >= (best_mask.sum(), -best_cost):
            best_pose, best_mask = pose, mask
            
    return best_pose, best_mask

def align_similarity(source, target):
    r"""
    Fit a similarity transform to corresponding camera centers.

    Input:
        source: (N,3) source world coord., target: (N,3) target world coord.; N >= 3.
        Matching rows represent the same camera; reject nearly collinear configurations.
    Return:
        scale: scalar, R: (3,3) proper rotation, t: (3,) translation.
        target_j \approx scale * R @ source_j + t; reflections are not allowed.
    """
    
    # Convert both center arrays to NumPy; matching rows must represent cameras with the same filename.
    source, target = np.asarray(source), np.asarray(target)
    
    # Require matching array shapes and at least three 3D correspondences for similarity alignment.
    if len(source) < 3 or source.shape != target.shape:
        raise ValueError("Alignment requires >=3 corresponding 3D centers.")
    
    # Subtract each coord. set's centroid to remove translation.
    r"""
    Taking the mean of target_j \approx s * R @ source_j + t gives \bar{target} \approx s * R @ \bar{source} + t.
    Subtracting the means gives b_j \approx s * R @ a_j,
    where a_j = source_j-\bar{source}, b_j = target_j-\bar{target}.
    First estimate R and s from the centered arrays, then recover t.
    """
    
    a, b = source - source.mean(0), target - target.mean(0)
    # Check that the spatial distributions of both source and target constrain alignment.
    for centered in (a, b):
        # Decompose centered = U @ \Sigma @ V^T using SVD, computing only singular values.
        # The diagonal entries of \Sigma indicate directional spread; similarity alignment requires more than a collinear configuration.
        sv = np.linalg.svd(centered, compute_uv=False)
        
        # Reject zero overall spread or a very small second singular value indicating near collinearity.
        if sv[0] <= 1e-12 or sv[1] < sv[0] * 1e-3:
            raise ValueError("Camera centers are nearly collinear; alignment is unreliable.")
        
    # H = (b.T @ a)/N is the centered cross-covariance in target-source order.
    r"""
    With column-vector points, H = \frac1N\sum_j b_j @ a_j^T.
    For row-array points, b.T @ a sums the same outer products.
    Decompose H = U @ \Sigma @ V^T using SVD. The diagonal entries of \Sigma are the singular values.
    Expanding the least-squares error yields a rotation-dependent cross term to maximize.
    Reversing source and target changes the rotation direction, so retain the b.T @ a order.
    """
    U, sv, Vt = np.linalg.svd(b.T @ a / len(a))
    
    # D = \operatorname{diag}(1,1,\det(U @ V^T)) prevents a reflection (det = -1).
    D = np.diag([1, 1, np.linalg.det(U @ Vt)])
    
    # Construct the proper rotation R = U @ D @ V^T, with R^T @ R = I and det(R) = 1.
    R = U @ D @ Vt
    
    # s = tr(\Sigma @ D)/mean(\|a_j\|_2^2): divide the aligned cross-correlation by the source variance.
    # Since \Sigma and D are diagonal, sum the elementwise product of sv and diag(D) for the numerator.
    scale = np.sum(sv * np.diag(D)) / np.mean(np.sum(a * a, axis=1))
    
    # t = \bar{target}-s * R @ \bar{source} makes the transformed source centroid match the target centroid.
    t = target.mean(0) - scale * R @ source.mean(0)

    return float(scale), R, t


def skew(v):
    r"""
    Construct a skew-symmetric matrix representing a cross product as matrix multiplication.

    Input:
        v: (3,) vector [v_x,v_y,v_z].
    Return:
        The (3,3) matrix [v]_\times satisfying [v]_\times @ w = v\times w.
    """
    
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation_increment(omega):
    r"""
    Convert a Rodrigues rotation vector to a rotation matrix.

    Input:
        omega: (3,) rotation vector; its direction is the rotation axis and its norm is the angle in radians.
    Return:
        R: (3,3) rotation matrix; R^T @ R = I, det(R) = 1.
        The current joint BA calls cv2.Rodrigues directly inside unpack.
    """
    
    # Convert the rotation vector to a length-3 float array and pass it to Rodrigues.
    r"""
    Let \phi = \|omega\|_2 and n = omega/\phi.
    Then R = I + sin(\phi)*[n]_\times + (1-cos(\phi))*([n]_\times @ [n]_\times).
    """
    return cv2.Rodrigues(np.asarray(omega, dtype=float).reshape(3))[0]


def bundle_adjust(poses, points, observations, K, anchors, max_iterations=150,
                  variable_cameras=None):
    r"""
    Refine camera poses and 3D points with joint sparse BA using fixed K and observations.

    Input:
        poses: {image_id:(R_i,t_i)}; world-to-camera R_i:(3,3), t_i:(3,).
        points: {track_id:X_j}; X_j:(3,) world coord.
        observations: {track_id:{image_id:[u_ij,v_ij]}}; observed pixel coord. held fixed during the solve.
        K: (3,3) fixed intrinsic matrix, anchors: pose/scale reference camera IDs [a,b]; use the initial pair for global BA.
        max_iterations: positive function evaluation limit, passed to SciPy as max_nfev.
        variable_cameras: camera IDs to optimize; None selects all poses. Other camera poses remain fixed.
    Return:
        refined: refined poses dictionary with the same structure as the input.
        refined_points: refined points dictionary with the same structure as the input, in the original world coord.
        info: acceptance and convergence flags, SSE/RMSE history, solver termination status, and run settings.
        If optimization cannot proceed, return the input poses and points together with status information.
    """
    
    # The argument is named max_iterations, but SciPy receives it as the function evaluation limit max_nfev.
    max_nfev = max_iterations
    
    # Initialize status information to return even if optimization cannot proceed.
    info = {"performed": False, "accepted_steps": 0, "converged": False,
            "status": "insufficient_support", "method": "Joint SciPy sparse TRF / LSMR"}
    
    # Require a positive function evaluation budget.
    if max_nfev < 1:
        raise ValueError("BA evaluation limit must be positive.")
    
    # Require both anchor cameras in poses to fix the gauge.
    if len(anchors) != 2 or any(i not in poses for i in anchors):
        raise ValueError("BA needs two registered anchor cameras.")
    
    # Skip optimization if no observation refers to both an existing point and a registered camera.
    if not any(tid in points and any(i in poses for i in obs) for tid,obs in observations.items()):
        return poses, points, info
    
    # In local BA, optimize only selected cameras and keep boundary camera poses fixed.
    variable_cameras = set(poses) if variable_cameras is None else set(variable_cameras)
    if not variable_cameras <= set(poses):
        raise ValueError("Variable cameras must have registered poses.")

    # Check that every camera connects by observations to the first anchor or a fixed boundary camera.
    seen = {anchors[0]} | (set(poses)-variable_cameras)

    while True:
        # Copy the connected set and add cameras reached in this search pass.
        grown = set(seen)
        
        # Cameras observing the same 3D point are connected in the observation graph.
        for obs in observations.values():
            # Retain only registered cameras among this point's observed camera IDs.
            views = set(obs) & set(poses)
            # If any view belongs to the connected set, connect the other cameras sharing this point.
            if views & seen:
                # Include all views connected through the shared point.
                grown.update(views)
                
        # Stop searching when the connected set no longer grows.
        if grown == seen:
            break
        
        # Use the expanded set for the next search pass.
        seen = grown
        
    # Skip BA if cameras are disconnected from the anchor and fixed boundary cameras.
    if seen != set(poses):
        info["status"] = "disconnected_observation_graph"
        return poses, points, info
    
    # Measure solver runtime with a monotonic clock unaffected by wall-clock adjustments.
    started = time.monotonic()
    
    # a is the fixed-pose anchor; b is the camera used to fix scale.
    a, b = anchors
    
    # Save the original world-to-camera pose (R_a,t_a) for the coord. transform and its inverse.
    Ra, ta = poses[a]
    
    # Sort camera IDs to define camera array row order.
    cameras = sorted(poses)
    
    # Sort track IDs to define point array row order.
    point_ids = sorted(points)
    
    # ci[image_id] = camera array row index; distinguish image IDs from array indices.
    ci = {i:k for k,i in enumerate(cameras)}
    
    # pi[track_id] = point array row index; map sparse track IDs to consecutive array rows.
    pi = {i:k for k,i in enumerate(point_ids)}
    
    rows = [(tid,i,np.asarray(xy,float)) for tid,obs in observations.items()
            if tid in points for i,xy in obs.items() if i in poses]
    
    
    oc = np.array([ci[i] for tid,i,xy in rows])         # Camera row index for observation r, shape (M,).
    op = np.array([pi[tid] for tid,i,xy in rows])       # Point row index for observation r, shape (M,).
    
    # x_r = (u_r,v_r) contains observed pixels with shape (M,2), held fixed during BA.
    measured = np.array([xy for tid,i,xy in rows])
    
    # Transform the original world coord. to the first anchor's camera coord. as a temporary world frame.
    r"""
    Since X' = R_a @ X + t_a, X = R_a^T @ (X'-t_a).
    Substitution into Y_i = R_i @ X + t_i gives Y_i = (R_i @ R_a^T) @ X' + t_i-R_i @ R_a^T @ t_a.
    Thus R_i' = R_i @ R_a^T and t_i' = t_i-R_i @ R_a^T @ t_a.
    """
    initial = {i:(R@Ra.T,t-R@Ra.T@ta) for i,(R,t) in poses.items()}
    
    # Set the first camera to exact R_a' = I, t_a' = 0 without rounding residuals.
    initial[a] = (np.eye(3),np.zeros(3))
    
    # Transform each point to the same frame using X_j' = R_a @ X_j + t_a, with shape (N_p,3).
    X = np.array([Ra@points[tid]+ta for tid in point_ids])
    
    # Camera i has six parameters: [\omega_{ix},\omega_{iy},\omega_{iz},t_{ix},t_{iy},t_{iz}].
    # Flatten the (3,1) vector from cv2.Rodrigues(R) with ravel() and concatenate translation.
    camera_values = np.array([np.r_[cv2.Rodrigues(initial[i][0])[0].ravel(),initial[i][1]] for i in cameras])
    
    # Fix scale using the largest-magnitude translation component of the second anchor.
    r"""
    Monocular observations cannot distinguish a similarity X' = s * Q @ X + d, leaving seven gauge DoF.
    Fix the first camera's six pose components to constrain common rotation and translation.
    Constrain the remaining scale by fixing one translation component of the second camera to its initial value.
    The component k = argmax_l |t'_{b,l}| gives a more stable scale reference than a near-zero component.
    """
    axis = int(np.argmax(np.abs(initial[b][1])))
    
    # A near-zero fixed baseline component cannot stably constrain scale.
    if abs(initial[b][1][axis]) <= 1e-8:
        info["status"] = "degenerate_anchor_baseline"
        return poses, points, info
    
    # counts_j = \#\{r:op_r = j\}; bincount counts accepted observations per point.
    counts = np.bincount(op,minlength=len(point_ids))
    
    # Optimize positions only for points with at least two observations; keep other points at their initial positions.
    active = np.flatnonzero(counts>=2)
    
    # Initialize the (N_c,6) array to -1, indicating fixed parameters absent from the packed vector.
    camera_columns = np.full((len(cameras),6),-1,int)
    # Initialize the (N_p,3) array to -1 to store each point component's packed index.
    point_columns = np.full((len(point_ids),3),-1,int)
    
    packed = []
    for i in cameras:
        # Exclude boundary cameras from the packed vector to fix their entire poses.
        if i not in variable_cameras:
            continue
        # Inspect the three rotation-vector and three translation components in order.
        for k in range(6):
            # Exclude the first anchor's six components and the second anchor's translation index 3 + axis; fix seven global gauge DoF and any local boundary poses.
            if i==a or (i==b and k==3+axis):continue
            
            # The current list length is this camera parameter's index in the packed vector.
            camera_columns[ci[i],k]=len(packed)
            # Append the initial camera parameter value to the joint vector.
            packed.append(camera_values[ci[i],k])
            
    # Append position parameters for points with at least two observations.
    for k in active:
        # Assign three consecutive packed indices to point j's X/Y/Z components.
        point_columns[k]=np.arange(len(packed),len(packed)+3)
        # Append the three initial point components to the list.
        packed.extend(X[k])
        
    # \theta_0 = packed is the initial parameter vector for jointly optimizing free camera and point values.
    x0=np.array(packed)
    if not len(x0):
        info["status"] = "no_free_parameters"
        return poses, points, info
    
    # Packing free camera and point parameters into one \theta gives Jacobian shape (2M,N_var).
    sparsity=lil_matrix((2*len(rows),len(x0)),dtype=np.int8)
    
    # Observation r contributes \Delta u and \Delta v at residual indices 2r and 2r + 1.
    for r in range(len(rows)):
        # Collect the packed column indices for this observation's six camera and three point components.
        cols=np.r_[camera_columns[oc[r]],point_columns[op[r]]]
        
        cols=cols[cols>=0]          # Exclude fixed parameters marked -1 from the Jacobian's free columns.
        sparsity[2*r,cols]=1        # Mark \Delta u_r as depending on these camera/point parameters.
        sparsity[2*r+1,cols]=1      # \Delta v_r depends on the same parameters; columns for other cameras/points remain zero.
        
    def unpack(x):
        r"""
        Unpack the parameter vector into camera and point arrays.

        Input:
            x: (N_var,) free parameters; fixed parameters are not included in x.
        Return:
            rotations: (N_c,3,3), translations: (N_c,3), candidate_X: (N_p,3).
            Computation uses temporary world coord. defined by the first anchor camera.
        """
        
        # Copy initial camera and point arrays to build a candidate while preserving the original values.
        values=camera_values.copy();candidate_X=X.copy()
        
        # Components with camera_columns >= 0 are free parameters included in \theta.
        free=camera_columns>=0
        
        # Insert x[camera_columns] into free camera components; fixed components retain their copied initial values.
        values[free]=x[camera_columns[free]]
        
        # Point components with point_columns >= 0 are optimized parameters.
        free_points=point_columns>=0
        
        # Insert packed values into free point components and keep single-view points fixed.
        candidate_X[free_points]=x[point_columns[free_points]]
        
        # Compute each R_i from \omega_i using Rodrigues; do not optimize nine rotation matrix entries independently.
        rotations=np.array([cv2.Rodrigues(v[:3])[0] for v in values])
        
        return rotations,values[:,3:],candidate_X
    
    def residual(x):
        r"""
        Compute predicted-minus-observed pixel residuals for the fixed observations.

        Input:
            x: (N_var,) current joint parameter vector.
        Return:
            (2M,) residual vector [\Delta u_0,\Delta v_0,\ldots]^T.
            For an invalid projection, set both observation components to 10^{12}.
        """
        
        # Unpack the current joint parameter vector into cameras and points.
        R,t,candidate_X=unpack(x)
        
        # Y_r = R_{oc_r} @ X_{op_r} + t_{oc_r}; einsum performs a (3,3) @ (3,) product per observation.
        # R[oc]:(M,3,3), candidate_X[op]:(M,3), t[oc]:(M,3), yielding (M,3) camera coord.
        camera=np.einsum('nij,nj->ni',R[oc],candidate_X[op])+t[oc]
        
        # q_r = K @ Y_r; row arrays use q_r^T = Y_r^T @ K^T, so compute camera @ K.T.
        projected=camera@K.T
        
        # Mark observations with nonfinite q, Z_c <= 10^{-8}, or |q_3| <= 10^{-12}.
        invalid=(~np.isfinite(projected).all(axis=1))|(camera[:,2]<=1e-8)|(np.abs(projected[:,2])<=1e-12)
        
        # Suppress perspective division warnings only; penalize invalid observations below.
        with np.errstate(divide='ignore',invalid='ignore'):
            # r_r = [q_{r1}/q_{r3}-u_r,q_{r2}/q_{r3}-v_r].
            result=projected[:,:2]/projected[:,2:]-measured
            
        # Set both residual components of invalid observations to 10^{12} as a strong penalty.
        result[invalid]=1e12
        
        # Flatten (M,2) residuals to (2M,) in [\Delta u_0,\Delta v_0,\ldots] order.
        return result.ravel()
    
    # Compute r_0 = r(\theta_0) to check the initial geometry and SSE.
    initial_residual=residual(x0)
    
    # Stop for NaN/inf or invalid-geometry penalties, which indicate an invalid BA starting point.
    if not np.isfinite(initial_residual).all() or np.any(np.abs(initial_residual)>=1e12):
        info["status"] = "invalid_initial_geometry"
        return poses, points, info
    
    # SSE_0 = r_0^T @ r_0 = \sum_r(\Delta u_r^2 + \Delta v_r^2); sum both components of each observation.
    history=[float(initial_residual@initial_residual)]
    
    def progress(intermediate_result):
        r"""
        Record SSE history and print progress from the SciPy callback.

        Input:
            intermediate_result: current solver state; cost is 1/2 * SSE.
        Return:
            None. Append SSE to history; the callback update count may differ from nfev.
        """
        
        # SciPy intermediate cost is \frac12 SSE; multiply by 2 to record SSE history.
        history.append(float(2*intermediate_result.cost))
        
        # Print progress periodically based on history length, including the initial value.
        if len(history)%5==0:
            # RMSE = \sqrt{SSE/M}; divide by observation count M, not pixel component count 2M.
            print(f'Joint iteration {len(history)-1}: RMSE {np.sqrt(history[-1]/len(rows)):.7f} px; {time.monotonic()-started:.1f}s',flush=True)
            
    # Print the number of free variables, observations, and Jacobian dependencies.
    print(f'Joint BA: {len(x0)} variables, {len(rows)} observations; sparse Jacobian {sparsity.nnz} entries.',flush=True)
    
    # Solve min_theta (1/2)*\|r(\theta)\|_2^2 using SciPy TRF/LSMR.
    result=least_squares(residual,x0,jac='2-point',
                         jac_sparsity=sparsity.tocsr(),
                         method='trf',          # Trust-region reflective method.
                         tr_solver='lsmr',      # Sparse linear subproblem solver.
                         x_scale='jac',         # Scale variables based on Jacobian column norms.
                         loss='linear',         # SSE without a robust loss.
                         max_nfev=max_nfev,
                         tr_options={'maxiter':200,'atol':1e-5,'btol':1e-5},    # maxiter = 200 limits internal LSMR iterations; atol/btol are linear solver termination tolerances.
                         callback=progress)
    
    # Unpack the final \theta into camera rotations, translations, and points.
    R,t,new_X=unpack(result.x)
    
    # Recompute camera-space points for each accepted observation using the optimized geometry.
    camera=np.einsum('nij,nj->ni',R[oc],new_X[op])+t[oc]
    
    # Compute the final residual r_f on the same observation set.
    final_residual=residual(result.x)
    
    # SSE_f = r_f^T @ r_f; cost here is the full SSE, unlike SciPy's half-SSE cost.
    cost=float(final_residual@final_residual)
    
    # Check finite point and per-observation camera coord. and positive observation depths.
    valid=np.isfinite(new_X).all() and np.isfinite(camera).all() and np.all(camera[:,2]>1e-8)
    
    # Accept refinement only when geometry is valid and SSE_f <= SSE_0.
    accepted=bool(valid and cost<=history[0])
    
    # Restore the initial geometry if final geometry is invalid or SSE increased.
    if not accepted:
        # Restore initial parameters and initial SSE.
        R,t,new_X=unpack(x0);cost=history[0]
        
    # Transform refined poses from temporary anchor coord. back to the original world coord.
    r"""
    Substituting X' = R_a @ X + t_a into Y_i = R_i' @ X' + t_i' gives
    Y_i = (R_i' @ R_a) @ X + R_i' @ t_a + t_i'.
    Thus R_i = R_i' @ R_a and t_i = t_i' + R_i' @ t_a.
    Also restore points with X = R_a^T @ (X'-t_a) so cameras and points use the same coord. frame.
    """
    refined={i:(R[ci[i]]@Ra,t[ci[i]]+R[ci[i]]@ta) for i in cameras}
    
    # Copy the first anchor and all boundary poses unchanged, avoiding numerical round-trip changes.
    for i in cameras:
        if i==a or i not in variable_cameras:
            refined[i]=tuple(v.copy() for v in poses[i])
    
    # X_j = R_a^T @ (X_j'-t_a) restores points to the same original world coord. as the poses.
    refined_points={tid:Ra.T@(new_X[pi[tid]]-ta) for tid in point_ids}
    
    # Record termination status and SSE/RMSE; performed indicates acceptance, while converged requires both solver success and acceptance.
    info={'method':'Joint SciPy sparse TRF / LSMR','performed':accepted,'converged':bool(result.success and accepted),
          'status':('converged' if result.success else 'max_evaluations') if accepted else 'invalid_final_geometry', 'solver_message':str(result.message),'solver_status':int(result.status),'nfev':int(result.nfev),
          'njev':int(result.njev),'variables':len(x0),'observations':len(rows),
          'initial_rmse_px':float(np.sqrt(history[0]/len(rows))),
          'final_rmse_px':float(np.sqrt(cost/len(rows))), 'accepted_sse_history':history,
          'seconds':time.monotonic()-started,'optimality':float(result.optimality),
          'fixed_camera':a,'scale_camera':b,'scale_translation_axis':axis,
          'optimized_cameras':int(np.any(camera_columns>=0,axis=1).sum()),
          'fixed_cameras':[i for i in cameras if np.all(camera_columns[ci[i]]<0)],
          'scale_translation_value':float(initial[b][1][axis]),
          'initial_sse':history[0], 'final_sse':cost, 'attempts':int(result.nfev),
          'accepted_steps':sum(y < x for x,y in zip(history,history[1:])) if accepted else 0,
          'fixed_single_view_points':int((counts<2).sum()), 'optimized_points':len(active),
          'max_iterations':max_nfev, 'max_nfev':max_nfev,'lsmr_maxiter':200,'lsmr_atol':1e-5,'lsmr_btol':1e-5,
          'finite_positive_depth':bool(valid),'accepted':accepted,
          'jacobian':'2-point finite differences with camera-point sparsity',
          'loss':'squared pixel residual','observation_set':'fixed accepted observations'}

    return refined,refined_points,info
