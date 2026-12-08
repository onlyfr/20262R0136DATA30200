import argparse
import json
import csv
import numpy as np
from pathlib import Path
import cv2
import zhang
from corner import collect, read_image, write_image
from opencv import calibrate_opencv

# Checkerboard-A4-20mm-13x9.pdf: 14x10 squares.
BOARD_COLS = 13
BOARD_ROWS = 9
SQUARE_SIZE_M = 0.02

# 두 방법에 같은 평가 기준을 적용한다. 반환값은 전체 RMSE와 이미지별 RMSE 목록이다.
def errors(observed, predicted):
    # 각 점의 2차원 오차 dx^2+dy^2 제곱합을 계산한다.
    squared = [np.sum((a.reshape(-1, 2) - b.reshape(-1, 2)) ** 2, axis=1)
               for a, b in zip(observed, predicted)]
    # 전체 점을 합친 뒤 평균과 제곱근을 구한다.
    return float(np.sqrt(np.mean(np.concatenate(squared)))), [float(np.sqrt(s.mean())) for s in squared]

# 계산된 수치를 JSON/CSV로, 재투영과 왜곡 보정 결과를 이미지로 저장한다.
def save_results(output, paths, observed, results, metadata):
    output = Path(output)
    payload = {"metadata": metadata, "methods": {}}
    rows = []
    
    for name, result in results.items():
        # predictions는 각 보정 방법의 투영 모델로 계산된 좌표이다.
        rms, per_view = errors(observed, result["predictions"])
        
        # NumPy 배열은 JSON에 바로 넣을 수 없어 list로 변환한다. 원래 수치 정밀도를 저장한다.
        payload["methods"][name] = {
            "K": result["K"].tolist(),
            "distortion": None if result["distortion"] is None else result["distortion"].tolist(),
            "rmse_px": rms,
            "views": [{"file": str(p), "R": r.tolist(), "t_m": t.tolist(), "rmse_px": error}
                      for p, (r, t), error in zip(paths, result["poses"], per_view)]}
        
        # Zhang LM의 종료 정보 또는 OpenCV 자체 RMS가 있으면 함께 기록한다.
        for key in ("refinement", "opencv_rms"):
            if key in result:
                payload["methods"][name][key] = result[key]
                
        for index, (path, obs, pred, error) in enumerate(zip(paths, observed, result["predictions"], per_view)):
            rows.append([name, str(path), error])
            image = read_image(path)
            # 초록 원=검출점, 빨간 십자=재투영점. 정수 반올림은 그림을 그릴 때만 적용한다.
            # RMSE는 반올림 전 소수 좌표로 계산하므로 표시와 계산의 정밀도가 다르다.
            for a, b in zip(obs, pred):
                cv2.circle(image, tuple(np.rint(a).astype(int)), 4, (0, 255, 0), 1)
                cv2.drawMarker(image, tuple(np.rint(b).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
            cv2.putText(image, "Observed: green | Projected: red", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
            write_image(output / "reprojection" / name / f"{index:03d}_{path.stem}.png", image)
        print(f"{name}: RMSE = {rms:.6f} px\nK =\n{result['K']}")
    
    # allow_nan=False는 NaN/inf를 정상 JSON 결과처럼 기록하지 못하게 한다.
    (output / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    
    # 한글 경로를 위한 처리이다.
    with (output / "errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "image", "rmse_px"])
        writer.writerows(rows)
        
    # 첫 번째 검출 성공 이미지에 대한 왜곡 보정 예시를 저장한다.
    if "opencv" in results:
        opencv = results["opencv"]
        original = read_image(paths[0])
        # 같은 K를 사용해 왜곡을 제거한다. 
        corrected = cv2.undistort(original, opencv["K"], opencv["distortion"])
        write_image(output / "undistorted_opencv.png", corrected)


def main():
    parser = argparse.ArgumentParser(description="Run one calibration stage independently")
    
    # 예: python main.py --stage corners --images images
    # 이후 python main.py --stage zhang 또는 --stage opencv로 저장된 대응점을 재사용한다.
    # 상대 경로의 기준은 실행한 현재 작업 폴더이므로 code 폴더에서 실행한다.
    parser.add_argument("--stage", choices=("corners", "zhang", "opencv"), required=True)
    parser.add_argument("--images", type=Path, default=Path("data/images"), help="Input photos (corners stage only)")
    parser.add_argument("--corners", type=Path, default=Path("output/corners/correspondences.json"), help="Saved correspondences (calibration stages)")
    parser.add_argument("--output", type=Path, help="Defaults to output/<stage>")
    parser.add_argument("--distortion", type=str.lower, choices=("true", "false"),
                        default=None, help="OpenCV only: estimate distortion (default: true)")
    args = parser.parse_args()
    if args.distortion is not None and args.stage != "opencv":
        parser.error("--distortion is only supported with --stage opencv")
        
    # 옵션을 생략하면 왜곡 추정=true이다. false만 명시적으로 추정을 끈다.
    estimate_distortion = args.distortion != "false"
    
    # 기본적으로 왜곡 포함 OpenCV 결과를 opencv 폴더에, 왜곡 없는 OpenCV 결과는 opencv_no_distortion 폴더에 저장한다.
    # output을 지정할 경우 그 경로로 저장되며, 같은 이름의 파일은 덮어쓴다.
    output_name = "opencv_no_distortion" if args.stage == "opencv" and not estimate_distortion else args.stage
    output = args.output or Path("output") / output_name
    
    # 결과 저장
    try:
        output.mkdir(parents=True, exist_ok=True)
        
        # Corner Detection 단계
        # 대응점과 로그를 저장하며, 보정은 실행하지 않는다. 
        if args.stage == "corners":
            # 사진별 3D/2D 좌표와 영상 크기, 보드 크기를 함께 저장한다.
            objects, images, paths, size, log = collect(args.images.resolve(), BOARD_COLS, BOARD_ROWS, SQUARE_SIZE_M, output)
            
            # 파일 경로는 절대 경로로 저장한다.
            (output / "detection_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
            
            data = {"image_size_wh": size, "inner_corners_cols_rows": [BOARD_COLS, BOARD_ROWS],
                    "square_size_m": SQUARE_SIZE_M,
                    "views": [{"file": str(p.resolve()), "object_points": obj.tolist(), "image_points": img.tolist()}
                              for p, obj, img in zip(paths, objects, images)]}
            
            (output / "correspondences.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            
            print(f"Detected corners: {len(paths)}/{len(log)} images")
            print(f"Saved outputs to {output.resolve()}")
            return
        
        # Calibration 단계
        # 우선 코너 검출로 얻은 대응점 파일을 읽는다. 
        data = json.loads(args.corners.read_text(encoding="utf-8"))
        paths = [Path(v["file"]) for v in data["views"]]
        
        # JSON 숫자를 배정밀도 배열로 복원한다. 
        objects = [np.asarray(v["object_points"], dtype=np.float64) for v in data["views"]]
        images = [np.asarray(v["image_points"], dtype=np.float64) for v in data["views"]]
        size = tuple(data["image_size_wh"] or ())
        
        # 선형 보정에 필요한 최소 view 수를 확인한다.
        if len(paths) < 3:
            raise ValueError("Need at least 3 successful views in the saved corners file.")
        
        # Zhang's method
        if args.stage == "zhang":
            
            # normalized DLT -> K -> R,t -> LM. 초기 결과도 별도 키로 저장한다.
            refined = zhang.calibrate(objects, images)
            results = {"zhang_linear": refined.pop("linear"), "zhang": refined}
            print("Zhang refinement:", refined["refinement"]["status"])
            
            # 최대 시도 횟수나 damping 한계로 멈춘 경우 수렴 성공이 아니다.
            if not refined["refinement"]["converged"]:
                print("WARNING: LM stopped without meeting a convergence tolerance.")
                
        # OpenCV
        else:
            results = {"opencv": calibrate_opencv(objects, images, size, estimate_distortion=estimate_distortion)}
            
        # 설정 및 OpenCV 버전도 기록하여 어떤 조건으로 얻은 결과인지 확인할 수 있게 한다.
        save_results(output, paths, images, results, {
            "stage": args.stage, "corners_source": str(args.corners.resolve()),
            "image_size_wh": size, "inner_corners_cols_rows": data["inner_corners_cols_rows"],
            "square_size_m": data["square_size_m"], "opencv_version": cv2.__version__,
            "pose_convention": "X_camera = R @ X_board + t; first inner corner is origin",
            "rmse_definition": "sqrt(mean(dx^2 + dy^2)) over all detected points",
            "zhang_model": "pinhole with zero skew; NumPy LM refinement; no distortion",
            "opencv_model": ("zero skew; nonlinear calibration with k1,k2,p1,p2,k3 distortion"
                             if estimate_distortion else "zero skew; all five distortion coefficients fixed to zero"),
            "opencv_estimate_distortion": estimate_distortion if args.stage == "opencv" else None,
        })
        print(f"Saved outputs to {output.resolve()}")
        
    # 입력/파일/API 오류를 알리고 실패 종료 코드 1로 끝낸다.
    except (ValueError, OSError, KeyError, TypeError, cv2.error) as exc:
        parser.exit(1, f"Stage failed: {exc}\n")

if __name__ == "__main__":
    main()
