import numpy as np

def _normalize(points):
    r"""
    2D 좌표의 중심과 크기를 조절하여 DLT 계산의 수치적 불균형을 줄인다.
    
    입력:
        points: (N, 2) 형태의 world(Z=0) 좌표 또는 image 좌표
        
    반환값:
        정규화 좌표: 중심이 (0, 0), 중심으로부터 평균 거리가 \sqrt{2}
        transform: 원래 동차 좌표를 정규화 좌표로 변환하는 3x3 행렬 T
    """
    
    # 점들에 대한 평균을 구한다. center = [\bar{x}, \bar{y}]
    center = points.mean(axis=0)
    
    # 중심에서 각 점까지의 평균 거리를 계산한다.
    # d = 1/N (\sum_{i=1}^{N} \sqrt{(x_i - \bar{x})^2 + (y_i - \bar{y})^2})
    distance = np.linalg.norm(points - center, axis=1).mean()
    
    # 점들이 지나치게 한 곳에 모인 경우에는 중단한다.
    if distance < 1e-12:
        raise ValueError("Coincident points cannot determine a homography.")
    
    # 크기 조절 배율을 계산한다.
    # s = \sqrt{2}/d, 변환 후 평균 거리는 sd = \sqrt{2}이다.
    scale = np.sqrt(2) / distance
    
    # 같은 변환을 행렬로 표현한다.
    # T [x y 1]^T = [s(x-\bar{x}) s(y-\bar{y}) 1]^T
    transform = np.array([[scale, 0, -scale * center[0]],
                          [0, scale, -scale * center[1]], 
                          [0, 0, 1]])
    
    return (points - center) * scale, transform


def estimate_homography(world_xy, image_xy):
    r"""
    Normalized DLT를 거친 이미지의 homography H를 추정한다.
    
    입력:
        world_xy: 보드 평면의 (X, Y). (N, 2), 단위 m
        image_xy: 대응하는 (u, v). (N, 2), 단위 pixel
        
    반환값:
        H: image 좌표 ~ H @ [X, Y, 1]을 만족하는 3x3 행렬
    """
    
    world_xy = np.asarray(world_xy, dtype=float)
    image_xy = np.asarray(image_xy, dtype=float)
    
    # 두 배열의 형태가 같은가, (N, 2) 형태인가, 대응점이 최소 4개인가 확인하고 그렇지 않으면 중단한다.
    if world_xy.shape != image_xy.shape or world_xy.ndim != 2 or world_xy.shape[1] != 2 or len(world_xy) < 4:
        raise ValueError("Need at least four matching 2D points.")
    
    # world/image 좌표를 각각 정규화한다.
    world, tw = _normalize(world_xy)
    image, ti = _normalize(image_xy)
    
    # 대응점 마다 DLT 식을 2개씩 구성한다.
    rows = []
    for (x, y), (u, v) in zip(world, image):
        # h = [h_{11}, h_{12}, h_{13}, ... , h_{31}, h_{32}, h_{33}]^T
        # u = (h_{11}x + h_{12}y + h_{13}) / (h_{31}x + h_{32}y + h_{33})
        # v = (h_{21}x + h_{22}y + h_{23}) / (h_{31}x + h_{32}y + h_{33})
        rows.extend([[-x, -y, -1, 0, 0, 0, u*x, u*y, u],
                     [0, 0, 0, -x, -y, -1, v*x, v*y, v]])
        
    # 모든 대응점의 식을 쌓아 Ah = 0, A \in R^{2N x 9}를 구성한다.
    a = np.asarray(rows)
    
    # rank(A) < 8인 경우 homography 해가 유일하게 정해지지 않으므로 중단한다.
    if np.linalg.matrix_rank(a) < 8:
        raise ValueError("Degenerate homography correspondences.")
    
    # SVD로 해를 구하고, vt[-1]로 가장 작은 특잇값에 대응하는 오른쪽 특이벡터를 얻는다.
    _, _, vt = np.linalg.svd(a, full_matrices=a.shape[0] < a.shape[1])
    # H를 3x3 행렬로 복원하고 역정규화한다.
    # vt[-1].reshape(3, 3)는 \tilde{H} 즉, 정규화된 homography이므로
    # T_{i}p_{i} ~ \tilde{H} T_{w} p_{w} => p_{i} ~ (T_{i}^{-1} \tilde{H} T_{w}) p_{w} 이다.
    h = np.linalg.inv(ti) @ vt[-1].reshape(3, 3) @ tw
    
    # H를 Frobenius norm으로 나누어 norm을 1로 맞춘다.
    return h / np.linalg.norm(h)


def _v(h, i, j):
    r"""
    h_{i}^T @ B @ h_{j}를 B의 독립 원소에 대한 선형식으로 표현한다.
    
    B = [B_{11} B_{12} B_{13} \\ B_{21} B_{22} B_{23} \\ B_{31} B_{32} B_{33}]
    여기서 B = K^{-T} @ K^{-1}에서 대칭 행렬이므로 독립적인 원소만을 취해
        벡터 b=[B_{11}, B_{12}, B_{22}, B_{13}, B_{23}, B_{33}]^T로 쓸 수 있다.
    
    입력:
        h: 3x3 homography H
        i, j: H의 열 인덱스
        
    반환값:
        v_ij: 길이 6의 계수 벡터
        h_{i}^T @ B @ h_{j}=v_{ij}^T b 를 만족한다.
    """
    
    # h[:, i]는 모든 행에서 i번째 열을 취하는 것으로 a = h_{i} = [a_{0} a_{1} a_{2}]^T 이다.
    a, b = h[:, i], h[:, j]
    
    # a^T B b를 전개하고 B의 원소로 묶는다.
    return np.array([a[0]*b[0],                 # B_{11} 계수
                     a[0]*b[1]+a[1]*b[0],       # B_{12} 계수
                     a[1]*b[1],                 # B_{22} 계수
                     a[2]*b[0]+a[0]*b[2],       # B_{13} 계수  
                     a[2]*b[1]+a[1]*b[2],       # B_{23} 계수
                     a[2]*b[2]])                # B_{33} 계수


def estimate_intrinsics(homographies):
    r"""
    여러 이미지의 H로 공통 intrinsic K를 추정한다.
    
    입력:
        homographies: 이미지별 3x3 H의 목록
        
    반환값:
        K: [[f_{x}, 0, c_{x}], [0, f_{y}, c_{y}], [0, 0, 1]] (skew=0). 단위 pixel
    """
    
    # H가 3개 미만이라면 중단한다.
    if len(homographies) < 3:
        raise ValueError("Zhang calibration needs at least three distinct tilted views.")
    
    # 이미지별 제약을 쌓아서 V를 구성한다.
    # _v(h, 0, 1):                  h_{1}^T B h_{2} = 0. 두 회전 열이 직교한다.
    # _v(h, 0, 0) - _v(h, 1, 1):    h_{1}^T B h_{1} = h_{2}^T B h_{2}. 두 회전 열의 norm이 같다.
    v = np.asarray([row for h in homographies
                    for row in (_v(h, 0, 1), _v(h, 0, 0) - _v(h, 1, 1))])
    # Vb = 0, V \in R^{2n x 6}를 만족한다.
    
    # skew=0이므로 B_{12}=0을 반영한다. (인덱스 1을 제거함)
    v = v[:, [0, 2, 3, 4, 5]]
    
    # 각 열의 norm \sqrt{\sum_{i} V_{ij}^2}를 구한다.
    scales = np.linalg.norm(v, axis=0)
    
    # 어떤 열이 전부 0이면 이후 0으로 나누게 되는 상황에서 문제가 발생하므로 중단한다.
    if np.any(scales == 0):
        raise ValueError("Insufficient camera pose diversity.")
    
    # v / scales를 통해 해당 열을 그 열의 norm으로 나누어 norm을 1로 만들고, SVD로 해를 구한다.
    # s는 큰 순서로 정렬된 특잇값 5개이다.
    # vt[-1]로 가장 작은 특잇값에 대응하는 오른쪽 특이벡터를 얻는다.
    _, s, vt = np.linalg.svd(v / scales, full_matrices=False)
    
    # 제약이 중복되는지 검사하는 것으로, 두 번째 최솟값이 최대 특잇값과 비교해 너무 작으면 중단한다.
    if s[-2] < s[0] * 1e-10:
        raise ValueError("Degenerate views: capture more varied checkerboard tilts.")
    
    # 열 스케일링을 원래 변수로 복원한다.
    b = vt[-1] / scales
    
    # 추정한 원소로 B를 구성한다.
    matrix = np.array([[b[0], 0., b[2]], [0., b[1], b[3]], [b[2], b[3], b[4]]])
    
    # B의 부호를 선택한다.
    if np.trace(matrix) < 0:
        matrix = -matrix
        
    # Cholesky 분해로 K를 복원한다. B = L @ L^T를 만족하는 하삼각행렬 L을 구한다.
    try:
        # B = K^{-T} @ K^{-1} = L @ L^T => K = L^{-T}
        k = np.linalg.inv(np.linalg.cholesky(matrix).T)
    # 추정한 B가 양의 정부호(pd)가 아니면 분해에 실패하므로, 중단한다.
    except np.linalg.LinAlgError as exc:
        raise ValueError("Invalid intrinsic estimate. Check corners, poses and lens distortion.") from exc
   
    # B를 동차식(homogeneous)으로 구했으므로 K_{33}으로 나누어 정규화(K_{33} = 1)한다.
    return k / k[2, 2]


def estimate_extrinsics(k, h):
    r"""
    K와 한 이미지의 H에서 extrinsic R,t를 복원한다.
    
    입력:
        k: 공통 intrinsic K, h: 해당 이미지의 H
        
    반환값:
        r: 3x3 회전행렬, t: 길이 3의 이동 벡터. (world 좌표와 같은 단위 m)
    """
    
    # K^{-1} @ H를 계산한다.
    # H = \eta K[r_{1} r_{2} t] => K^{-1} @ H = \eta [r_{1} r_{2} t]
    basis = np.linalg.solve(k, h)
    
    # R의 열은 norm이 1이므로, 이상적으로 basis의 첫 두 열의 norm은 모두 |\eta|이다.
    # 즉 ||K^{-1} h_{1}|| = ||K^{-1} h_{2}|| = |\eta|여야 한다.
    # 그러나 노이즈에 의해 두 norm이 다를 수 있으므로 평균 길이의 역수를 사용한다.
    scale = 2 / (np.linalg.norm(basis[:, 0]) + np.linalg.norm(basis[:, 1]))
    
    # basis[:, 2]는 \eta*t이고, basis[2, 2]는 \eta*t_{z}이다. t_{z}가 양수가 되도록 부호를 택한다.
    # scale을 곱해 복원한 t_z가 양수가 되도록 scale의 부호를 선택한다.
    if basis[2, 2] < 0:
        scale = -scale
        
    # 전치한 배열을 행별로 나누어, 원래 행렬의 세 열 r_{1}, r_{2}, t를 각각 구한다.
    r1, r2, t = (scale * basis).T
    
    # R을 만들기 위해 세 번째 회전 열을 r_{1} x r_{2} (외적)으로 만들고, 열 방향으로 묶는다.
    # Q = [r_{1} r_{2} r_{1} x r_{2}]
    rough_r = np.column_stack((r1, r2, np.cross(r1, r2)))
    
    # 노이즈에 의해 Q가 정확한 회전행렬이 아닐 수 있으므로 우선 Q를 SVD를 통해 Q=U @ S @ V^T로 분해한다.
    u, _, vt = np.linalg.svd(rough_r)
    
    # R = U @ diag(1, 1, det(U @ V^T)) @ V^T 로 보정한다.
    # R^T @ R = I, det(R) = 1을 만족하는 회전행렬 중 Q와 Frobenius 거리가 가장 가까운 R을 구한다.
    r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return r, t


def project_points(points, k, r, t):
    r"""
    왜곡 없는 pinhole 모델로 3D world 좌표를 2D image 좌표에 사영한다.
    
    입력:
        points: (N, 3) world 좌표, k: K, r: R, t: 이동 벡터
        
    반환값:
        (N, 2) 형태의 (u, v), 단위 pixel
    """
    
    # world 좌표에서 camera 좌표로 변환한다. P_{c} = R @ P_{w} + t
    camera = np.asarray(points) @ r.T + np.asarray(t).reshape(1, 3)
    
    # 하나라도 깊이 Z_{c}가 0이하라면 중단한다. 카메라 뒤쪽의 점과 0으로 나누는 경우를 막는다.
    if np.any(camera[:, 2] <= 0):
        raise ValueError("Estimated checkerboard points are behind the camera.")
    
    # K를 적용하여 image의 동차 좌표를 구한다.
    # K @ P_{c} = Z_{c} * [u, v, 1]^T이다.
    pixels = camera @ k.T
    
    # Z 성분으로 나누어 u = f_{x} (X_{c} / Z_{c}) + c_{x}, v = f_{y} (Y_{c} / Z_{c}) + c_{y}를 얻는다.
    return pixels[:, :2] / pixels[:, 2:3]


def calibrate(object_points, image_points, refine=True):
    r"""
    직접 구현한 Zhang 보정의 전체 단계를 실행한다.
    
    입력:
        object_points: 이미지별 3D world(board) 좌표 목록, 단위 m
        image_points: 같은 순서의 2D image 좌표 목록, 단위 pixel
        refine: True이면 선형 초기 추정 후 LM refinement 수행
        
    반환값:
        refine=True:    LM refinement 후 최종 보정 결과, 선형 초기 결과, LM 종료 정보
        refine=False:   선형 초기 보정 결과
    """
    
    # world 좌표 목록과 image 좌표 목록의 수가 다르면 중단한다.
    if len(object_points) != len(image_points):
        raise ValueError("Object/image view counts differ.")
    
    # 이미지별 H를 구한다. Z = 0인 평면이므로 obj[:, :2]로 X, Y 좌표만 사용한다.
    hs = [estimate_homography(obj[:, :2], img.reshape(-1, 2))
          for obj, img in zip(object_points, image_points)]
    
    # shared K와 이미지별 R, t를 복원한다.
    # poses = [(R_{1}, t_{1}), (R_{2}, t_{2}), ... ]
    k = estimate_intrinsics(hs)
    poses = [estimate_extrinsics(k, h) for h in hs]
    
    # 초기 K, R, t로 world 좌표를 image 좌표에 재투영한다.
    predictions = [project_points(obj, k, r, t)
                   for obj, (r, t) in zip(object_points, poses)]
    
    # refinement 전 결과를 기록한다.
    linear = {"K": k, "distortion": None, "poses": poses, "predictions": predictions}
    
    # refinement를 요청하지 않았다면 초기 결과만 반환한다.
    if not refine:
        return linear
    
    # 초기 K, R, t를 시작으로 LM refinement을 수행하고 반환한다.
    result = refine_calibration(object_points, image_points, k, poses)
    result["linear"] = linear
    return result


def rotation_vector_to_matrix(omega):
    r"""
    Rodrigues vector \omega를 3x3 R로 변환한다.

    \phi = ||\omega||, n = \omega / \phi일 때 R = I + \sin(\phi)[n]_{x} + (1 - \cos(\phi))[n]_{x}^2 
    
    [\omega]_{x} = \phi[n]_{x}를 대입하면
        R = I + (\sin(\phi) / \phi)[\omega]_{x} + ((1 - \cos(\phi)) / \phi^2)[\omega]_{x}^2 이다.
        
    두 계수는 \phi -> 0에서 각각 1, 1/2로 수렴한다. 
    이 극한값을 반영한 \sinc 표현으로 \phi=0에서도 계산하며, [\omega]_{x} = 0이므로 R = I가 된다.
    """
    
    # 회전벡터의 세 성분을 꺼낸다.
    x, y, z = omega
    
    # [\omega]_{x: 임의의 벡터 p에 대해 [\omega]_{x} @ p = \omega x p를 만족하는 반대칭 행렬이다.
    w = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    
    # \phi = ||\omega||
    angle = np.linalg.norm(omega)
    
    # np.sinc(x) = \sin(\pi x) / (\pi x)이므로 np.sinc(\phi / \pi) = \sin(\phi) / \phi이다.
    # 이는 \phi = 0일 때 \sinc(0) = 1이므로 0/0 문제를 피할 수 있다.
    a = np.sinc(angle / np.pi)
    
    # np.sinc(\phi / (2\pi)) = \sin(\phi/2) / (\phi/2)이고, 반각공식 1 - \cos(\phi) = 2\sin^2(\phi/2)에 의해
    # 0.5 * np.sinc(\phi / (2\pi))^2 = 2\sin^2(\phi/2) / \phi^2 = (1 - \cos(\phi)) / \phi^2 이다. (\phi = 0이면 1/2)
    # 1 - \cos(\phi)를 직접 계산하면 \phi가 작을 때 오차가 생기므로 이 형태를 사용한다.
    b = 0.5 * np.sinc(angle / (2 * np.pi)) ** 2
    
    # R = I + (\sin(\phi) / \phi)[\omega]_{x} + ((1 - \cos(\phi)) / \phi^2)[\omega]_{x}^2
    return np.eye(3) + a * w + b * (w @ w)


def rotation_matrix_to_vector(r):
    r"""
    3x3 R을 Rodrigues vector \omega = \phi n으로 변환한다. (rotation_vector_to_matrix의 역변환)

    R = I + \sin(\phi)[n]_{x} + (1 - \cos(\phi))[n]_{x}^2 에서
        \tr(R) = 1 + 2\cos(\phi)                (\tr([n]_{x}) = 0, \tr([n]_{x}^2) = -2)
        R - R^T = 2\sin(\phi)[n]_{x}            ([n]_{x}^2는 대칭이므로 상쇄됨)
    이므로 \phi는 trace에서, n은 반대칭 성분에서 얻는다. \phi는 [0, \pi] 범위로 택한다.
    """
    
    # \phi = \arccos((\tr(R) - 1)/2)
    # clip()을 통해 반올림 오차로 arccos의 인자가 [-1, 1]을 벗어나는 것을 막는다.
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1., 1.))
    
    # R - R^T = 2\sin(\phi)[n]_{x}의 성분을 벡터로 꺼낸다(vee 연산). 즉 vee = 2\sin(\phi) n이다.
    vee = np.array([r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]])
    # 따라서 \omega = \phi n = (\phi / (2\sin(\phi))) vee 이다.
    
    # \phi -> 0이면 \phi / (2\sin(\phi)) -> 1/2이므로 \omega ≈ vee/2를 사용한다. (\phi = 0이면 \omega = 0, 즉 R = I)
    if angle < 1e-7:
        return vee / 2
    
    # \phi가 \pi에 가까우면 \sin(\phi)가 작아 불안정해지므로 이를 고려한다.
    if np.pi - angle < 1e-5:
        
        # [n]_{x}^2 = nn^T - I이므로 R의 대칭 성분은
        # (R + R^T)/2 = I + (1 - \cos(\phi))(nn^T - I) = \cos(\phi) I + (1 - \cos(\phi)) nn^T 이다.
        # n 방향의 고윳값은 1, n에 수직인 방향의 고윳값은 \cos(\phi) ≈ -1이다.
        _, vectors = np.linalg.eigh((r + r.T) / 2)
        
        # eigh는 고윳값을 오름차순으로 반환하므로, 최대 고윳값에 대응하는 마지막 열이 n이다.
        axis = vectors[:, -1]
        
        # 고유벡터의 부호를 vee와 맞춘다.
        if axis @ vee < 0:
            axis = -axis
            
        # \omega = \phi n
        return angle * axis
    
    # 일반적인 경우: \omega = (\phi / (2\sin(\phi))) vee
    return angle / (2 * np.sin(angle)) * vee


def _unpack_parameters(theta):
    r"""
    1차원 최적화 벡터 theta를 K와 이미지별 R, t로 되돌린다.
    theta = [f_{x}, f_{y}, c_{x}, c_{y}, omega_{1(3)}, t_{1(3)}, ... , omega_{n(3)}, t_{n(3)}]
    """
    
    # intrinsic parameters
    fx, fy, cx, cy = theta[:4]
    
    # NaN 또는 무한대, 초점거리가 0 이하이면 중단한다.
    if not np.all(np.isfinite(theta)) or fx <= 0 or fy <= 0:
        raise ValueError("Invalid refinement parameters.")
    
    # skew=0인 K를 구성한다.
    k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    
    # 이미지별로 6개씩 묶는다.
    # p[:3]: 회전벡터를 R로 변환, p[3:]: t
    poses = [(rotation_vector_to_matrix(p[:3]), p[3:].copy())
             for p in theta[4:].reshape(-1, 6)]
    return k, poses


def refine_calibration(object_points, image_points, k, poses, max_iterations=100):
    r"""
    재투영 오차 제곱합(SSE)을 줄이는 LM refinement를 수행한다.
    
    입력:
        object_points, image_points: 이미지별 대응점 목록
        k, poses: 선형 보정으로 얻은 초기 K와 이미지별 R,t
        max_iterations: 최대 갱신 시도 횟수(거부한 시도도 포함), 기본 100
        
    반환값:
        최종 K, R, t, predictions, distortion(None), refinement(종료 정보) 등
    """
    
    # 이미지별 world 좌표 및 검출된 image 좌표를 실수 배열로 변환한다.
    objects = [np.asarray(p, float) for p in object_points]
    observed = [np.asarray(p, float).reshape(-1, 2) for p in image_points]
    
    # 초기 K, R, t를 하나의 최적화 벡터 theta로 묶는다.
    # np.r_[]을 통해 회전벡터와 t를 연결하여 길이 6의 벡터를 생성한다.
    theta = np.concatenate(([k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
                            *[np.r_[rotation_matrix_to_vector(r), t] for r, t in poses]))

    def evaluate(params):
        r"""
        후보 parameter를 재투영하여 residual과 예측 좌표를 반환한다.
        바깥 함수의 objects, observed를 사용한다.
        """
        
        # 후보 벡터를 K와 이미지별 R, t로 복원한다. (camera는 K를 의미한다.)
        camera, extrinsics = _unpack_parameters(params)
        
        # 후보 K, R, t로 모든 world 좌표를 재투영한다.
        predicted = [project_points(obj, camera, r, t)
                     for obj, (r, t) in zip(objects, extrinsics)]
        
        # residual = 검출 좌표 - 재투영 좌표 즉, 잔차를 계산한다.
        # ravel()은 각 이미지의 (N, 2) 오차를 [du1, dv1, du2, dv2, ...]로 펼친다.
        residual = np.concatenate([(obs-pred).ravel() for obs, pred in zip(observed, predicted)])
        
        # NaN 또는 무한대 후보가 생기면 중단한다.
        if not np.all(np.isfinite(residual)):
            raise ValueError("Nonfinite residual.")
        
        return residual, predicted

    # 초기 parameter에서 residual과 재투영 좌표를 계산한다.
    residual, predictions = evaluate(theta)
    
    # residual의 내적으로 오차 제곱합(SSE)을 구한다.
    cost = float(residual @ residual)
    
    # 초기 SSE를 기록한다.
    initial_cost = cost
    history = [cost]
    
    # mu: 초기 damping 크기, accepted: 수락한 갱신 횟수, attempts: 갱신 시도 횟수
    mu, accepted, attempts = 1e-3, 0, 0
    
    # 반복을 모두 소진하면 "max_iterations" 상태로 남는다.
    status = "max_iterations"
    
    # None이면 현재 theta에서 Jacobian을 계산한다.
    jacobian = None
    
    for _ in range(max_iterations):
        # SSE가 매우 작으면 종료한다.
        if cost <= 1e-20:
            status = "residual_tolerance"
            break
        
        # 초기 시점 또는 이전 갱신을 수락한 경우 Jacobian을 다시 구한다.
        if jacobian is None:
            # (residual 개수, parameter 개수) 만큼의 공간을 확보한다.
            jacobian = np.empty((residual.size, theta.size))
            
            for j in range(theta.size):
                # parameter 크기에 비례하는 미분 step을 사용한다.
                step = 1e-6 * max(1., abs(theta[j]))
                
                # 기존 theta를 수정하지 않도록 후보 두 개를 복사한다.
                plus, minus = theta.copy(), theta.copy()
                
                # j번째 parameter를 각각 증가/감소시킨다.
                plus[j] += step
                minus[j] -= step
                
                # 중앙 차분법으로 residual의 j번째 parameter 미분을 계산한다.
                jacobian[:, j] = (evaluate(plus)[0] - evaluate(minus)[0]) / (2 * step)
                
            # 정규방정식의 행렬 J^T @ J를 만든다.
            normal = jacobian.T @ jacobian
            
            # J^T * r(residual)을 계산한다. 이는 LM update에 사용한다.
            gradient = jacobian.T @ residual
            
            # diag(J^T @ J)는 J의 각 열의 제곱합이다.
            # 제곱근을 취해 parameter별 민감도의 크기(열 norm)을 구한다.
            scale = np.sqrt(np.maximum(np.diag(normal), 1e-12))
            
            # D = diag(scale)일 때 D^{-1} @ normal @ D^{-1}을 계산한다.
            # scale[:, None]: 행 방향 나눗셈
            # scale[None, :]: 열 방향 나눗셈
            scaled_normal = normal / scale[:, None] / scale[None, :]
            
            # gradient도 같은 변수 scale에 맞춰 변환한다.
            scaled_gradient = gradient / scale
            
            # scaled gradient가 충분히 작으면 종료한다.
            if np.max(np.abs(scaled_gradient)) < 1e-8:
                status = "gradient_tolerance"
                break
            
        attempts += 1
        
        # scaled normal에 \mu I를 더하여 damping 항을 적용한다.
        # (J^T @ J + \mu * diag(J^T @ J)) * \delta = - J^T r를 만족하는 \delta를 찾는다.
        delta = np.linalg.solve(scaled_normal + mu * np.eye(theta.size), -scaled_gradient) / scale
        
        try:
            # 현재 parameter에 delta를 더한 후보를 평가하고 SSE를 계산한다.
            candidate_residual, candidate_predictions = evaluate(theta + delta)
            candidate_cost = float(candidate_residual @ candidate_residual)
            
        except ValueError:
             # 양수가 아닌 초점거리나 잘못된 깊이 등의 후보는 무한 비용으로 처리한다.
            candidate_cost = float("inf")
        
        # SSE가 감소한 경우에만 후보를 수락한다.
        if candidate_cost < cost:
            old_cost = cost
            
            # theta를 후보 위치로 이동한다.
            theta += delta

            # 값들을 갱신한다.
            residual, predictions, cost = candidate_residual, candidate_predictions, candidate_cost
            history.append(cost)
            accepted += 1
            
            # 성공한 경우 damping을 줄여 Gauss-Newton에 가깝게 만든다.
            mu = max(mu / 3, 1e-12)
            jacobian = None
            
            # 수락 전후의 SSE 감소량이 기준 이하이면 종료한다.
            # old_cost>=1이면 상대 기준, 그보다 작으면 절대 기준으로 작동한다.
            if old_cost - cost <= 1e-10 * max(1., old_cost):
                status = "cost_tolerance"
                break
            
            # 파라미터 크기를 고려한 상대적인 갱신량이 작으면 종료한다.
            if np.max(np.abs(delta) / (1 + np.abs(theta))) < 1e-9:
                status = "step_tolerance"
                break
            
        else:
            # SSE가 감소하지 않았으므로 후보를 거부한다.
            # theta, residual, predictions, cost는 기존 값을 유지한다.
            # damping을 키워 다음 갱신을 더 보수적으로 시도한다.
            mu *= 10
            
            # theta가 그대로이므로 Jacobian도 그대로 재사용한다.
            # damping을 지나치게 키워도 진행하지 못하면 중단한다.
            if mu > 1e16:
                status = "damping_limit"
                break
            
    # 최종 parameter 벡터를 K와 이미지별 R,t로 복원한다.
    camera, extrinsics = _unpack_parameters(theta)
    
    return {"K": camera, 
            "distortion": None, 
            "poses": extrinsics, 
            "predictions": predictions,
            "refinement": {"status": status,                            # 실제 종료 조건의 이름
                           "converged": status.endswith("tolerance"),   # tolerance로 끝나면 수렴 조건을 만족한 것이고, max_iterations, damping_limit은 False이다.
                           "attempts": attempts,                        # 거부한 후보까지 포함한 갱신 시도 횟수
                           "accepted_steps": accepted,                  # 실제 수락한 갱신 횟수
                           "initial_sse": initial_cost,                 # 초기 및 최종 SSE
                           "final_sse": cost,
                           "accepted_sse_history": history,             # 초기값과 수락된 단계의 SSE 목록
                           "max_iterations": max_iterations,            # 설정한 최대 반복 횟수
                           "jacobian": "central finite differences",    # 사용한 Jacobian 계산 방식
                           "distortion": "not modeled"}}                # 왜곡 모델링 여부 (미구현)
