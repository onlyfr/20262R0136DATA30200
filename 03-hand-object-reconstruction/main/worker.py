"""별도 모델 환경에서 실행하는 공통 진입점."""

import argparse
from contextlib import contextmanager
import gc
import os
import time
import traceback
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
from hoi import common
from hoi.common import ModelPool, PREFIX


def execute(stage, ctx):
    """전달받은 실행 문맥으로 해당 영상의 모델 단계를 호출한다."""
    runtime = {"python": sys.version, "executable": sys.executable, "packages": {}}
    for name in [
        "torch",
        "numpy",
        "scipy",
        "trimesh",
        "smplx",
        "pytorch3d",
        "nvdiffrast",
        "kaolin",
    ]:
        try:
            runtime["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    import torch

    runtime.update(
        {
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
    )
    if torch.cuda.is_available():
        runtime["gpu"] = torch.cuda.get_device_name(0)
    (Path(ctx["cache"]) / f"{stage}.runtime.json").write_text(
        json.dumps(runtime, indent=2), encoding="utf-8"
    )
    common.seed_everything(ctx["config"]["seed"])
    importlib.import_module(f"hoi.{stage}").run(ctx)


@contextmanager
def video_log(path):
    """Python logging과 C/CUDA 확장의 fd 출력을 모두 영상별 로그로 보낸다."""
    sys.stdout.flush()
    sys.stderr.flush()
    with Path(path).open("w", encoding="utf-8") as log:
        saved = [os.dup(fd) for fd in (1, 2)]
        try:
            for fd in (1, 2):
                os.dup2(log.fileno(), fd)
            # 스트림 객체는 유지한다. 외부 logging handler가 첫 영상의 닫힌
            # 파일 객체를 붙잡지 않도록 fd의 목적지만 바꾼다.
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            log.flush()
            for fd, original in zip((1, 2), saved):
                os.dup2(original, fd)
                os.close(original)


def serve(stage, execute):
    """stdin의 context 경로 하나마다 완료 응답. 실패 시 해당 단계 전체를 중단한다."""
    from hoi import common
    import torch

    default_type = torch.tensor([]).type()
    default_dtype = torch.get_default_dtype()
    pool = ModelPool()
    common.MODEL_POOL = pool
    try:
        for line in sys.stdin:
            path = Path(json.loads(line)["context"])
            ctx = json.loads(path.read_text(encoding="utf-8"))
            log = Path(ctx["cache"]) / f"{stage}.log"
            start = time.monotonic()
            event_start = len(pool.events)
            response = {"context": str(path), "ok": False}
            with video_log(log):
                try:
                    # FoundationPose는 내부에서 CUDA default tensor type을 전역으로 바꾼다.
                    torch.set_default_tensor_type(default_type)
                    torch.set_default_dtype(default_dtype)
                    execute(stage, ctx)
                    response["ok"] = True
                except Exception as exc:
                    traceback.print_exc()
                    response["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    gc.collect()
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    response["seconds"] = time.monotonic() - start
                    response["models"] = pool.events[event_start:]
                    (Path(ctx["cache"]) / f"{stage}.execution.json").write_text(
                        json.dumps(response, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            print(PREFIX + json.dumps(response, ensure_ascii=False), flush=True)
            if not response["ok"]:
                break
    finally:
        common.MODEL_POOL = None
        pool.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=["sam3", "moge", "haptic", "sam3d", "foundationpose", "postprocess"],
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--context", type=Path)
    mode.add_argument("--batch", action="store_true")
    args = parser.parse_args()
    if args.batch:
        serve(args.stage, execute)
    else:
        execute(args.stage, json.loads(args.context.read_text(encoding="utf-8")))
