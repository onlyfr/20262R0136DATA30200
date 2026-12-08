import cv2
import numpy as np


# 같은 대응점을 OpenCV 보정에 전달하고 직접 구현과 공통된 결과 형식으로 반환한다.
def calibrate_opencv(object_points, image_points, image_size, estimate_distortion=True):

    """
    estimate_distortion 값에 따라 왜곡 계수 추정 여부를 설정한다.
    
    True: 기본 왜곡 계수 (k1, k2, p1, p2, k3)를 고정하지 않고 추정한다.
    False:
        FIX_K1, FIX_K2, FIX_K3: 방사 왜곡 계수를 고정한다. (초기값 0)
        ZERO_TANGENT_DIST: 접선 왜곡 계수 p1, p2를 0으로 고정한다.
    """
    flags = 0 if estimate_distortion else (
        cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
        | cv2.CALIB_ZERO_TANGENT_DIST)
    

    """ cv2.calibrateCamera: 3D world(board) 좌표와 검출된 2D image 좌표를 이용하여 카메라 보정을 수행한다.
    내부 초기화와 비선형 refinement를 포함하며, skew s=0 이다.

    입력:
        object_points: 이미지별 world(board) 좌표 (X, Y, Z), 단위 m, np.float32
        image_points: 각 world(board) 좌표와 대응하는 image 좌표 (u, v), 단위 pixel, np.float32
        image_size: 영상 크기 (W, H), 단위 pixel
        None, None: 초기 K와 왜곡 계수를 외부에서 제공하지 않음
        flags: 왜곡 계수 추정/고정 옵션

        종료 조건: 두 조건 중 하나를 만족하면 반복을 종료한다.
            MAX_ITER: 최대 100회 반복
            EPS: epsilon=1e-9를 수렴 판단 기준으로 전달

    반환값:
        rms: 전체 대응점에 대한 재투영 RMS 오차, 단위 pixel
        k: 3×3 내부 파라미터 행렬 K
        distortion: 왜곡 계수 (k1, k2, p1, p2, k3)
        rvecs: 이미지별 Rodrigues 회전벡터
        tvecs: 이미지별 이동 벡터 t, 단위 m
        
        단, 실제 내부 반복 횟수와 종료 사유는 반환되지 않는다.
    """
    rms, k, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [np.asarray(p, np.float32) for p in object_points],
        [np.asarray(p, np.float32) for p in image_points], image_size, None, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9))

    # Rodrigues 회전벡터를 3×3 회전행렬 R로 변환하고, t를 길이 3의 배열로 정리한다.
    # R,t는 world(board) 좌표를 camera 좌표로 변환한다: P_c = R @ P_w + t.
    poses = [(cv2.Rodrigues(rv)[0], tv.reshape(3)) for rv, tv in zip(rvecs, tvecs)]
    
    # 반환된 K,R,t와 왜곡 계수를 모두 반영하여 image 좌표를 다시 계산한다.
    predictions = [cv2.projectPoints(obj, rv, tv, k, distortion)[0].reshape(-1, 2)
                   for obj, rv, tv in zip(object_points, rvecs, tvecs)]
    
    return {"K": k, "distortion": distortion.reshape(-1), "poses": poses,
            "predictions": predictions, "opencv_rms": float(rms)}
