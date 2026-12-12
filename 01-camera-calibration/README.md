# Camera Calibration

Checkerboard 이미지에서 corner를 검출한 뒤, 동일한 2D–3D correspondences를 사용해 Zhang 방식과 OpenCV의 camera calibration 결과를 비교한다.

이 폴더에서 다음 명령을 실행한다. 사진은 data/images/에 준비한다.

```powershell
python code/main.py --stage corners --images data/images
python code/main.py --stage zhang
python code/main.py --stage opencv
```

검출한 corner 좌표와 calibration 결과는 output/에 저장된다.
