# Camera Calibration

체커보드 사진에서 코너를 검출하고, 같은 대응점으로 Zhang 보정과 OpenCV 보정을 실행한다.

이 폴더에서 다음 명령을 실행한다. 사진은 data/images/에 준비한다.

```powershell
python code/main.py --stage corners --images data/images
python code/main.py --stage zhang
python code/main.py --stage opencv
```

검출한 대응점과 보정 결과는 output/에 저장된다.
