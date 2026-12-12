# 단안 RGB 영상에서의 손–물체 상호작용 복원

DATA302 기초컴퓨터비전이론및응용 기말 프로젝트. 고정 카메라로 촬영한 RGB 영상에서 오른손의 MANO 자세와 물체의 실제 크기 메시, 프레임별 물체 자세를 복원한다. 여섯 영상에 같은 설정을 적용하며, 손과 물체의 궤적은 하나의 카메라 좌표계에서 미터 단위로 표현한다. 과제에서 제공한 데이터와 평가 규약은 [공식 과제 저장소](https://github.com/sihyeok000/DATA302_Final_Project)에 있다.

## 최종 결과

![탁구채를 쥔 오른손과 탁구채의 3D 복원 결과](assets/easy_02-front.png)

*`easy_02` 프레임 150 · 정면 렌더링*

| 제출 | Overall | Object | Hand | Interaction |
|---|---:|---:|---:|---:|
| 63번 · 빈 캐시에서 전체 재실행 | **83.18** | 85.5 | 91.2 | 62.5 |

이전 실행은 83.09점이었다. 같은 코드로 입력 프레임부터 다시 실행한 63번을 최종 제출본으로 선택했다.

[영상별 공식 점수](docs/results.md)

## 복원 과정

1. **영상 관측.** SAM3로 손과 물체의 마스크를 얻고, MoGe로 깊이와 카메라 내부 파라미터를 추정한다.
2. **손과 물체 초기화.** HaPTIC의 MANO 손을 PnP로 원본 영상에 맞춘다. SAM 3D Objects로 대표 프레임에서 물체 메시를 만들고, FoundationPose로 영상 전체의 물체 자세를 추적한다.
3. **공동 정합.** 영상 전체에서 공유할 물체 크기를 정한 뒤, 손목과 물체 자세를 한 번의 최적화 함수에서 조정한다. 먼저 80회 동안 마스크와 물체 앞면의 깊이를 중심으로 자세를 맞춘다. 이때 정한 접촉 부위를 바탕으로 다음 120회에는 접촉 거리와 손·물체의 가림 순서까지 맞춘다. 손가락 자세와 손 형상은 이 과정에서 고정한다.

[파이프라인 설명](docs/pipeline.md) · [공통 설정](main/hoi/settings.py) · [후처리 구현](main/hoi/postprocess.py)

## 실행 방법

최종 실행 환경은 Windows 11, Python 3.12.16, PyTorch 2.8.0+cu128, GeForce RTX 5070 Ti였다. 라이브러리 버전과 외부 모델별 Git 커밋은 [실행 환경 기록](실행환경.txt)에 정리했다.

- 입력 프레임은 `data/<video_id>/frames/000000.jpg`부터 순서대로 배치한다. [공식 입력 데이터 안내](https://github.com/sihyeok000/DATA302_Final_Project#3-input-videos)
- 오른손 모델 파일은 `mano_models/MANO_RIGHT.pkl`에 배치한다. [MANO 모델 배포처](https://mano.is.tue.mpg.de/)
- 외부 모델 소스는 `submodules/`에 준비한다. 모델별 체크포인트 경로는 [기본 설정](main/hoi/settings.py)에 정의돼 있다. SAM3 점 프롬프트와 SAM 3D 대표 프레임 번호는 [main/prompts/](main/prompts/)에 포함돼 있다.

프로젝트 루트에서 모델 의존성을 설치한 Python 환경으로 실행한다. 먼저 사전 검사에서 `ready`가 `true`인지 확인한다.

```powershell
python main/run.py --check
python main/run.py all
```

완료되면 `results/<video_id>.json`에 손과 물체의 궤적이, `results/<video_id>.glb`에 물체 메시가 저장된다. 여섯 영상의 출력은 총 12개 파일이다. 파일 형식과 좌표계의 상세 정의는 [공식 출력 명세](https://github.com/sihyeok000/DATA302_Final_Project#5-final-output-format)를 따른다.
