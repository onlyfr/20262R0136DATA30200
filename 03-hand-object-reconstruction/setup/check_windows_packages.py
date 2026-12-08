"""모델/가중치 없이, 설치된 라이브러리를 개별 프로세스에서 import 검사한다."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


MODULES = (
    'numpy', 'scipy', 'cv2', 'matplotlib', 'pandas', 'skimage', 'open3d',
    'omegaconf', 'hydra', 'timm', 'pytorch_lightning', 'smplx', 'chumpy',
    'manopth', 'xformers.ops', 'triton', 'pytorch3d._C', 'kaolin._C',
    'spconv.pytorch', 'cumm', 'warp', 'gsplat', 'nvdiffrast.torch',
    'utils3d', 'utils3d_moge', 'flex_gemm.ops', 'pymeshfix._meshfix', 'pyrender',
    'sam3.model_builder', 'moge.model.v1', 'moge.model.v3',
    'haptic.models.haptic', 'sam3d_objects',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--libraries-only', action='store_true',
                        help='모델 구현 import를 생략하고 설치 라이브러리만 검사')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(LIDRA_SKIP_INIT='true', ATTN_BACKEND='sdpa', SPARSE_ATTN_BACKEND='sdpa')
    if sys.platform == 'win32':
        env['PYOPENGL_PLATFORM'] = 'win32'
    # 모델 생성이나 notebook.inference의 OS 호출 없이 패키지만 검사한다.
    failures = []
    print(f'Python: {sys.executable}', flush=True)
    model_modules = {'sam3.model_builder', 'moge.model.v1', 'moge.model.v3',
                     'haptic.models.haptic', 'sam3d_objects'}
    modules = [name for name in MODULES if not (args.libraries_only and name in model_modules)]
    for name in modules:
        code = f'import importlib; importlib.import_module({name!r})'
        try:
            result = subprocess.run([sys.executable, '-c', code], cwd=root, env=env,
                                    capture_output=True, text=True, errors='replace', timeout=120)
        except subprocess.TimeoutExpired:
            failures.append(name)
            print(f'FAIL {name}: import timeout', flush=True)
            continue
        if result.returncode:
            failures.append(name)
            print(f'FAIL {name}\n{result.stderr.strip()}', flush=True)
        else:
            print(f'OK   {name}', flush=True)
    code = ('import json, torch; print(json.dumps(dict(torch=torch.__version__, '
            'cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())))')
    result = subprocess.run([sys.executable, '-c', code], cwd=root, env=env,
                            capture_output=True, text=True, errors='replace', timeout=60)
    print(result.stdout.strip() or result.stderr.strip(), flush=True)
    if result.returncode:
        failures.append('torch CUDA status')
    elif not json.loads(result.stdout)['cuda_available']:
        failures.append('torch CUDA unavailable')
    print(json.dumps({'import_ok': not failures, 'failed': failures}, ensure_ascii=False))
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
