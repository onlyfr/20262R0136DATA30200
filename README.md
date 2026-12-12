# DATA302 기초컴퓨터비전이론및응용

2026학년도 2학기 과제 세 편의 최종 제출 코드다. 카메라 보정에서 시작해 여러 시점의 3D 구조를 복원하고, 기말 프로젝트에서는 단안 RGB 영상 속 손과 물체의 움직임을 추정한다.

| 과제 | 구현 내용 |
|---|---|
| [01 · Camera Calibration](01-camera-calibration/) | 체커보드 코너 검출, Zhang 보정과 OpenCV 보정 비교 |
| [02 · Structure from Motion](02-structure-from-motion/) | 프레임 간 특징점 매칭, 카메라 궤적 및 점군 복원 |
| [03 · Hand–Object Reconstruction](03-hand-object-reconstruction/) | 손·물체 궤적 공동 최적화, 최종 공식 점수 83.18 |

## 기말 프로젝트 복원 결과

![탁구채를 쥔 오른손과 탁구채의 3D 복원 결과](03-hand-object-reconstruction/assets/easy_02-front.png)

단안 RGB 영상에서 복원한 손과 탁구채를 정면에서 렌더링했다. (`easy_02`, 프레임 150)

[실행 환경과 라이브러리 버전](03-hand-object-reconstruction/실행환경.txt) · [설치 파일](03-hand-object-reconstruction/setup/)
