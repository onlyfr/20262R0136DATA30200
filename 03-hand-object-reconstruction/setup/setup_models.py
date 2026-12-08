"""설치용 도구: 외부 모델 소스를 고정 commit으로 복원한다. 가중치는 받지 않는다."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'main'))
from hoi.settings import MODEL_LOCK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    lock_path=args.root/'configs/models.lock.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8')) if lock_path.is_file() else MODEL_LOCK
    for name, spec in lock.items():
        target = args.root / spec['path']
        if target.exists() and any(target.iterdir()):
            commit = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
            if commit != spec['commit']:
                raise RuntimeError(f'{target}에 다른 버전이 있습니다. 기존 파일을 보존하고 중단합니다')
            print(f'{name}: {commit} 준비됨')
            continue
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'init', str(target)], check=True)
        subprocess.run(['git', '-C', str(target), 'remote', 'add', 'origin', spec['url']], check=True)
        subprocess.run(['git', '-C', str(target), 'fetch', '--depth', '1', 'origin', spec['commit']], check=True)
        subprocess.run(['git', '-C', str(target), 'checkout', '--detach', 'FETCH_HEAD'], check=True)


if __name__ == '__main__':
    main()
