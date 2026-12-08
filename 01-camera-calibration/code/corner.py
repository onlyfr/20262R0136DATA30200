from pathlib import Path
import cv2
import numpy as np


# 이미지 파일의 바이트를 읽고 OpenCV의 BGR 배열로 변환한다. (한글 경로 가능)
def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image

# 확장자에 맞게 이미지를 인코딩한 후 저장한다.
def write_image(path, image):
    path = Path(path)
    # 출력 폴더가 없으면 상위 폴더까지 생성하고, 이미 있으면 그대로 사용한다.
    path.parent.mkdir(parents=True, exist_ok=True)
    
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(path)


# 검출할 내부 코너의 3D world(board) 좌표를 만든다. cols/rows는 내부 코너 수이다.
def board_points(cols, rows, square_size):
    if cols < 2 or rows < 2 or not np.isfinite(square_size) or square_size <= 0:
        raise ValueError("Need at least 2x2 inner corners and a positive square size.")
    
    # 보드가 평면이므로 Z=0. square_size를 m로 주면 좌표와 최종 t의 단위도 m가 된다.
    points = np.zeros((rows * cols, 3), dtype=np.float32)
    
    # 첫 행의 열 방향으로 먼저 나열한다: (0,0), (1,0), ... 다음 행 (0,1), ...
    # 검출된 코너 순서와 대응시키며, 첫 검출 코너를 보드 원점으로 삼는다.
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return points


# 폴더의 사진을 순회하여 world(board) 좌표, 검출된 image 좌표, 성공 파일, 영상 크기, 처리 기록을 반환한다.
def collect(image_dir, cols, rows, square_size, output_dir):
    template = board_points(cols, rows, square_size)
    
    # 파일명 문자열 순서로 정렬한다. 
    paths = sorted(p for p in Path(image_dir).iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    if not paths:
        raise ValueError(f"No supported images in {image_dir}")
    
    objects, corners_list, accepted, log = [], [], [], []
    size = None
    
    for index, path in enumerate(paths):
        try:
            image = read_image(path)
            
        # 디코딩에 실패한 사진은 기록만 남기고 다음 사진으로 넘어간다.
        except ValueError as exc:
            log.append({"file": str(path), "status": str(exc)})
            continue
        
        # 코너 검출에는 색상보다 명암 변화가 필요하므로 grayscale을 사용한다.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        
        """ cv2.findChessboardCorners: checkerboard의 내부 코너를 검출한다.
        입력:
            gray: 입력 grayscale 영상
            (cols, rows): 내부 코너의 열/행 (13, 9)
            ADAPTIVE_THRESH: 주변 영역의 밝기에 따라 이진화 기준을 조절하여 
                            그림자 등으로 조명이 불균일한 영상의 패턴 검출을 돕는다.
            NORMALIZE_IMAGE: 히스토그램 평활화로 명암 대비를 조절한다.
        
        반환값:
            found: 모든 내부 코너를 찾아 순서대로 배열했는지 여부
            corners: (rows*cols, 1, 2) 형태의 배열. (117, 1, 2), corners[i, 0]에 i번째 코너의 (u, v)가 저장된다.
        """
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        
        # 전체 패턴을 찾지 못한 사진은 두 보정 방법 모두에서 제외한다.
        if not found:
            log.append({"file": str(path), "status": "corners_not_found"})
            continue
        
        # NumPy 영상 shape는 (높이, 너비), OpenCV의 imageSize는 (너비, 높이)이다.
        current_size = gray.shape[::-1]
        
        # 여러 사진이 동일한 K를 공유하려면 영상 크기 조건을 맞춰야 한다.
        if size is not None and current_size != size:
            raise ValueError(f"Image sizes differ: {path} is {current_size}, expected {size}. Use consistent resolution/orientation.")
        
        size = current_size
        

        """ cv2.cornerSubPix: 검출된 코너 위치를 subpixel 수준으로 정밀하게 보정한다.
        입력:
            gray: 입력 grayscale 영상
            corners: 초기 코너 좌표. 보정된 좌표로 갱신된다.
            (11, 11): 탐색 창의 절반 크기. 전체 창은 23x23 pixel이다.
            (-1, -1): 탐색 창의 중심에서 제외하는 영역 없음

            종료 조건 설정: 두 조건 중 하나를 만족하면 반복을 종료한다.
                MAX_ITER: 최대 50회 반복
                EPS: 코너 좌표의 변화량이 0.001 pixel 이하이면 종료
        
        반환값:
            corners: 보정된 코너 좌표 배열. (117, 1, 2) 형태
        """
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                  (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001))
        
        # 사진별 World(board) 좌표와 image 좌표를 같은 순서로 저장한다.
        objects.append(template.copy())
        
        # image 좌표를 (117, 1, 2)에서 (117, 2) 형태로 바꿔 저장한다.
        corners_list.append(corners.reshape(-1, 2))
        accepted.append(path)
        log.append({"file": str(path), "status": "accepted"})
        
        # 검출 결과를 이미지 파일로 저장한다.
        cv2.drawChessboardCorners(image, (cols, rows), corners, True)
        write_image(Path(output_dir) / "corners" / f"{index:03d}_{path.stem}.png", image)
        
    return objects, corners_list, accepted, size, log
