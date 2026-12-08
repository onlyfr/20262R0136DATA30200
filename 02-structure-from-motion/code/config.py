from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]      # Use project, the parent of the code directory, as the root path.
VIDEO = ROOT / "data" / "video.mp4"             # Path to the input video.
INTRINSICS = ROOT / "data" / "intrinsics.json"  # Path to the JSON file containing intrinsic parameters.
FRAMES = ROOT / "data" / "frames"               # Directory for extracted frames and the frame manifest.
PREPARATION = ROOT / "outputs" / "preparation" / "matches.json" # Path for cached feature matches and tracks.
OUTPUT = ROOT / "outputs" / "reconstruction"    # Directory for the SfM reconstruction (JSON and PLY).
VISUAL = ROOT / "outputs" / "visualization"     # Directory for visualizations of matches, the point cloud, and the camera trajectory.
COLMAP_MODEL = ROOT / "data" / "colmap"         # Directory containing the COLMAP TXT model used for comparison.

@dataclass
class Config:
    frame_interval_seconds: float = 1.0 # Frame extraction interval (seconds).
    sift_features: int = 4000           # Maximum number of SIFT features retained per frame.
    ratio: float = 0.75                 # Ratio test threshold.
    epipolar_px: float = 1.5            # E-RANSAC geometric verification threshold (pixels).
    min_matches: int = 30               # Minimum candidate matches for pair verification and minimum verified matches for initial pose evaluation.
    min_initial_points: int = 25        # Minimum number of initial 3D points.
    reprojection_px: float = 4.0        # Reprojection error threshold for triangulation validation and DLT RANSAC (pixels).
    min_angle_deg: float = 1.0          # Minimum angle between the two viewing rays used for triangulation (degrees).
    min_registration_inliers: int = 15  # Minimum number of inliers required for camera registration.
    pose_iterations: int = 600          # Number of DLT RANSAC iterations.
    bundle_adjustment: bool = True      # Whether to perform bundle adjustment.
    local_ba_cameras: int = 6           # Maximum local BA cameras, including the new camera and neighbors with shared observations.
    local_ba_iterations: int = 30       # Local BA function evaluation limit (max_nfev).
    ba_iterations: int = 150            # Joint BA function evaluation limit (max_nfev); finite-difference Jacobian calls are excluded.
    seed: int = 7                       # Random seed for OpenCV E-RANSAC and NumPy DLT RANSAC.

def make_intrinsics(values):
    r"""
    Construct a zero-skew K from four parameters in pixel units.
    Input: [f_x,f_y,c_x,c_y].
    Return: K with shape (3,3).
    K = \begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}.

    Divide K @ [X_c,Y_c,Z_c]^T = [f_xX_c + c_xZ_c, f_yY_c + c_yZ_c, Z_c]^T by its last component
    to obtain u = f_xX_c/Z_c + c_x and v = f_yY_c/Z_c + c_y.
    """

    # Split the four input values into focal lengths and the principal point. All values are in pixels.
    fx, fy, cx, cy = values

    # Require finite values and positive f_x,f_y for a valid pinhole K.
    if not np.isfinite(values).all() or fx <= 0 or fy <= 0:
        raise ValueError("Intrinsics must be finite with positive focal lengths.")
    
    # Construct K = \begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix} with skew = 0.
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)

def scale_intrinsics(K, source_size, target_size):
    r"""
    Scale the rows of K to account for image resizing.
    Input: K, source_size = (W_s,H_s), target_size = (W_t,H_t).
    Return: K' = S @ K, where S = \operatorname{diag}(W_t/W_s,H_t/H_s,1).
    
    K' = S @ K = \begin{bmatrix}s_xf_x & 0 & s_xc_x \\ 0 & s_yf_y & s_yc_y \\ 0 & 0 & 1 \end{bmatrix}
    Thus f'_x = s_xf_x, c'_x = s_xc_x, f'_y = s_yf_y, and c'_y = s_yc_y.
    source_size and target_size use (width,height), unlike NumPy image.shape[:2], which uses (height,width).
    """
    sw, sh = source_size
    tw, th = target_size

    # s_x = W_t/W_s, s_y = H_t/H_s
    # Scale the two pixel axes with K' = \operatorname{diag}(s_x,s_y,1) @ K.
    return np.diag([tw / sw, th / sh, 1.0]) @ K
