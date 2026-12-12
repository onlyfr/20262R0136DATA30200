# Hand–Object Reconstruction from Monocular RGB Video

DATA302 기초컴퓨터비전이론및응용 기말 프로젝트. 고정 카메라로 촬영한 RGB 영상에서 오른손의 MANO pose와 물체의 실제 크기 mesh, 각 frame의 object pose를 복원한다. 여섯 영상에 같은 설정을 적용한다. 손과 물체의 trajectory는 같은 camera coordinate system에서 표현하며 위치 단위는 미터다. 과제에서 제공한 데이터와 평가 규약은 [공식 과제 저장소](https://github.com/sihyeok000/DATA302_Final_Project)에 있다.

## 최종 결과

| 원본 RGB | MoGe Point Cloud | Hand–Object Reconstruction |
|:---:|:---:|:---:|
| <img src="assets/easy_02-rgb.jpg" width="320" alt="탁구채를 든 오른손이 보이는 원본 frame"> | <img src="assets/easy_02-depth-cloud.png" width="320" alt="MoGe depth map에서 복원한 point cloud"> | <img src="assets/easy_02-front.png" width="320" alt="복원한 오른손과 탁구채 mesh의 정면 렌더링"> |

`easy_02`의 frame 150을 비교했다. 가운데는 시각화용으로 다시 추정한 MoGe depth map을 3D 공간에 역투영한 point cloud다. 오른쪽은 최종 제출 결과를 정면에서 렌더링한 모습이다.

| 제출 | Overall | Object | Hand | Interaction |
|---|---:|---:|---:|---:|
| 63번 · 빈 캐시에서 전체 재실행 | **83.18** | 85.5 | 91.2 | 62.5 |

이전 실행은 83.09점이었다. 같은 코드로 입력 frame부터 다시 실행한 63번을 최종 제출본으로 선택했다.

[영상별 공식 점수](docs/results.md)

## 복원 과정

1. **Segmentation & Depth Estimation** — SAM3로 손과 물체의 segmentation mask를 얻고, MoGe로 depth map과 camera intrinsics를 추정한다.
2. **Pose Initialization & Tracking** — HaPTIC이 추정한 MANO hand pose를 PnP로 원본 영상에 맞춘다. SAM 3D Objects로 대표 frame에서 object mesh를 만들고, FoundationPose로 영상 전체의 object pose를 추적한다.
3. **Joint Optimization** — 영상 전체에 적용할 object scale을 정한 뒤, 한 번의 `optimize()` 호출로 손목과 물체의 pose를 함께 조정한다. Rigid 단계에서는 80회 동안 silhouette과 물체 앞면의 depth를 중심으로 pose를 맞춘다. 이 결과로 접촉 부위를 정하고, Joint 단계에서는 120회 동안 contact와 occlusion order도 함께 고려한다. 두 단계 모두 finger pose와 MANO shape는 고정한다.

[파이프라인 설명](docs/pipeline.md) · [공통 설정](main/hoi/settings.py) · [후처리 구현](main/hoi/postprocess.py)

## 실행 방법

최종 실행 환경은 Windows 11, Python 3.12.16, PyTorch 2.8.0+cu128, GeForce RTX 5070 Ti였다. 라이브러리 버전과 외부 모델별 Git 커밋은 [실행 환경 기록](실행환경.txt)에 정리했다.

- 입력 frame은 `data/<video_id>/frames/000000.jpg`부터 순서대로 배치한다. [공식 입력 데이터 안내](https://github.com/sihyeok000/DATA302_Final_Project#3-input-videos)
- 오른손 모델 파일은 `mano_models/MANO_RIGHT.pkl`에 배치한다. [MANO 모델 배포처](https://mano.is.tue.mpg.de/)
- 외부 모델 소스는 `submodules/`에 준비한다. 모델별 체크포인트 경로는 [기본 설정](main/hoi/settings.py)에 정의돼 있다. SAM3 point prompt와 SAM 3D 대표 frame 번호는 [main/prompts/](main/prompts/)에 포함돼 있다.

프로젝트 루트에서 모델 의존성을 설치한 Python 환경으로 실행한다. 먼저 사전 검사에서 `ready`가 `true`인지 확인한다.

```powershell
python main/run.py --check
python main/run.py all
```

완료되면 `results/<video_id>.json`에 손과 물체의 trajectory가, `results/<video_id>.glb`에 object mesh가 저장된다. 여섯 영상의 출력은 총 12개 파일이다. 파일 형식과 좌표계의 상세 정의는 [공식 출력 명세](https://github.com/sihyeok000/DATA302_Final_Project#5-final-output-format)를 따른다.
