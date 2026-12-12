# Structure from Motion

영상에서 frame을 추출한 뒤, frame 간 feature matching 결과를 이용해 camera trajectory와 3D point cloud를 복원한다. 실제 제출한 두 번째 패키지의 코드를 수록했다.

이 폴더의 data/video.mp4와 data/intrinsics.json을 준비한 뒤 실행한다.

```powershell
python code/main.py --stage extract
python code/main.py --stage match
python code/main.py --stage sfm
```

복원 결과는 outputs/reconstruction/에 저장된다. 입력 경로와 COLMAP 비교 설정은 [config.py](code/config.py)에 있다.
