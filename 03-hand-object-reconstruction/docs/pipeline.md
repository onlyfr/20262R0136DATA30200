# 최종 코드와 재현 절차

프로젝트 루트에서 기존 Python 환경으로 실행한다.

    .venv/Scripts/python.exe main/run.py --check
    .venv/Scripts/python.exe main/run.py all

main/run.py는 CLI, main/hoi/settings.py는 여섯 영상의 공통 설정, main/hoi/pipeline.py는 단계 실행과 캐시 검사를 담당한다. main/prompts/에는 수동 점과 대표 프레임이 들어 있다.

1. SAM3가 손과 물체 마스크를 만들고 MoGe가 깊이와 카메라 내부 파라미터를 추정한다.
2. HaPTIC과 PnP로 손 자세를 초기화하고, SAM 3D Objects로 물체 메시를 만든다.
3. FoundationPose가 물체를 추적한다. 깊이 불일치로 재등록할 때 기존 기준으로 후순위 후보도 검사한다.
4. postprocess.py에서 물체 크기를 정한 뒤 손목과 물체 자세를 Rigid 80회, Joint 120회 정합한다. Joint에서 접촉과 가림 순서를 함께 사용한다. 최종판의 손가락 자세와 손 형상은 고정한다.
5. results/에 영상별 JSON과 GLB를 내보내고 MANO 일관성을 검증한다.

입력은 data/, 모델 코드와 가중치는 submodules/, checkpoints/, mano_models/에 있다. 실행 버전과 외부 모델 커밋은 [실행 환경 기록](../실행환경.txt)에 있다.
