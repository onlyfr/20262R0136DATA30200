# DATA302 기초컴퓨터비전이론및응용

2026학년도 2학기 과제 세 편의 최종 제출 코드다. Camera calibration에서 시작해 여러 시점의 영상으로 3D 구조를 복원하고, 기말 프로젝트에서는 monocular RGB 영상에서 손과 물체의 움직임을 추정한다.

| 과제 | 구현 내용 |
|---|---|
| [01 · Camera Calibration](01-camera-calibration/) | Checkerboard corner detection, Zhang 방식과 OpenCV의 calibration 결과 비교 |
| [02 · Structure from Motion](02-structure-from-motion/) | Frame 간 feature matching, camera trajectory와 3D point cloud 복원 |
| [03 · Hand–Object Reconstruction](03-hand-object-reconstruction/) | 손과 물체의 trajectory를 함께 최적화, 최종 공식 점수 83.18 |

## 기말 프로젝트 복원 결과

| `easy_01` · Front View | `hard_02` · Front View |
|:---:|:---:|
| <img src="03-hand-object-reconstruction/assets/easy_01-front.gif" width="420" alt="빨간 상자를 잡아 돌리고 놓는 오른손"> | <img src="03-hand-object-reconstruction/assets/hard_02-front.gif" width="420" alt="파란 물체를 들어 돌리는 오른손"> |

| 원본 RGB | MoGe Point Cloud | Hand–Object Reconstruction |
|:---:|:---:|:---:|
| <img src="03-hand-object-reconstruction/assets/easy_02-rgb.jpg" width="320" alt="탁구채를 든 오른손이 보이는 원본 frame"> | <img src="03-hand-object-reconstruction/assets/easy_02-depth-cloud.png" width="320" alt="MoGe depth map에서 복원한 point cloud"> | <img src="03-hand-object-reconstruction/assets/easy_02-front.png" width="320" alt="복원한 오른손과 탁구채 mesh의 정면 렌더링"> |

`easy_02`의 frame 150을 비교했다. 가운데는 시각화용으로 다시 추정한 MoGe depth map을 3D 공간에 역투영한 point cloud다. 오른쪽은 최종 제출 결과를 정면에서 렌더링한 모습이다.

[실행 환경과 라이브러리 버전](03-hand-object-reconstruction/실행환경.txt) · [설치 파일](03-hand-object-reconstruction/setup/)
