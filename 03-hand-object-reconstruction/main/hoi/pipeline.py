"""단일 설정으로 여섯 영상을 처리하고 실행 근거와 중간 결과를 보존한다."""

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

from PIL import Image
import yaml

from .common import frame_paths, validate, PREFIX, sha256, stage_sources, FRAME_COUNTS
from .settings import MODEL_LOCK, default_config

STAGES = ("sam3", "moge", "haptic", "sam3d", "foundationpose", "postprocess")
DEPENDENCIES = {
    "sam3": (),
    "moge": ("sam3",),
    "haptic": ("sam3", "moge"),
    "sam3d": ("sam3", "moge"),
    "foundationpose": ("sam3", "moge", "sam3d"),
    "postprocess": ("sam3", "moge", "haptic", "sam3d", "foundationpose"),
}


def stage_plan(stage=None, start=None):
    """요청된 단계를 파이프라인 실행 순서에 맞춰 정리한다."""
    if start is not None:
        if stage is not None:
            raise ValueError("A starting stage can only be specified in all mode")
        if start not in STAGES:
            raise ValueError(f"Unknown starting stage: {start}")
        return STAGES[STAGES.index(start) :]
    if stage is None:
        return STAGES
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    return (stage,)


def read_manifest(path):
    """완료 기록을 읽고 파일이 없거나 손상됐으면 빈 기록을 반환한다."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


def outputs_intact(manifest, expected):
    """완료 기록의 파일 목록과 각 파일의 해시가 현재 산출물과 일치하는지 검사한다."""
    recorded = manifest.get("outputs", {})
    return (
        manifest.get("manifest_version") == 2
        and isinstance(recorded, dict)
        and set(recorded) == {str(p) for p in expected}
        and all(p.is_file() and recorded[str(p)] == sha256(p) for p in expected)
    )


def stage_identity(digest, dependencies):
    """현재 입력과 선행 출력의 연결을 같은 규칙으로 식별한다. 기존 직렬화를 유지한다."""
    return hashlib.sha256(
        json.dumps(
            {"input": digest, "dependencies": dependencies}, sort_keys=True
        ).encode()
    ).hexdigest()


def record_provenance(cache, provenance, stage, payload, dependencies):
    """단계별 기록과 이번 실행의 통합 기록을 함께 갱신한다."""
    provenance[stage] = {"input": payload, "dependencies": dependencies}
    for path, data in (
        (cache / f"{stage}.provenance.json", provenance[stage]),
        (cache / "provenance.json", provenance),
    ):
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def model_python(spec):
    """기본 python은 run.py의 환경을 사용한다. 모델별 별도 환경은 절대 경로로 지정한다."""
    executable = os.path.expandvars(spec["python"])
    return sys.executable if executable == "python" else executable


def merge_config(defaults, overrides):
    for key, value in overrides.items():
        if isinstance(defaults.get(key), dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected a mapping for configuration key {key}")
            merge_config(defaults[key], value)
        else:
            defaults[key] = value


def read_config(path=None):
    cfg = default_config()
    if path is not None:
        overrides = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("Expected a mapping in the configuration file")
        if {"version", "contact", "support_shape"} & overrides.keys():
            raise ValueError("Unsupported legacy top-level configuration. See hoi/settings.py")
        merge_config(cfg, overrides)
    if "normalization" in cfg["optimization"]:
        raise ValueError("Legacy normalization configuration is unsupported")
    if (
        min(
            cfg["optimization"]["batch_frames"],
            cfg["optimization"]["surface_points"],
            cfg["optimization"]["observation_points"],
        )
        <= 0
    ):
        raise ValueError("Batch and sample counts must be positive")
    if not cfg["optimization"]["stages"] or any(
        s["iterations"] <= 0 for s in cfg["optimization"]["stages"]
    ):
        raise ValueError("Postprocessing requires optimization stages with positive iteration counts")
    if cfg["optimization"]["max_scale_ratio"] <= 1:
        raise ValueError("max_scale_ratio must be greater than 1")
    return cfg


def resolve(root, value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else root / p


def prompt_file(directory):
    """제출본에 포함한 수동 입력을 우선 사용하고 데이터 폴더도 지원한다."""
    packaged = Path(__file__).resolve().parents[1] / "prompts" / f"{directory.name}.json"
    return packaged if packaged.is_file() else directory / "prompts.json"


def read_prompts(path, frames):
    """영상의 프롬프트 파일을 읽고 프레임 참조와 입력값을 검사한다."""
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(p) != {"representative_frame", "hand", "object"}:
        raise ValueError("prompts.json accepts only a representative frame and hand/object point prompts")
    if type(p["representative_frame"]) is not int or not 0 <= p[
        "representative_frame"
    ] < len(frames):
        raise ValueError("Invalid representative frame index")
    with Image.open(frames[0]) as image:
        w, h = image.size
    for target in ["hand", "object"]:
        if not isinstance(p[target], list) or not p[target]:
            raise ValueError(f"Point prompts are required for {target}")
        for click in p[target]:
            if set(click) != {"frame", "points", "labels"}:
                raise ValueError("Each point prompt must contain only frame, points, and labels")
            if type(click["frame"]) is not int or not 0 <= click["frame"] < len(frames):
                raise ValueError("Invalid point prompt frame index")
            if (
                not click["points"]
                or len(click["points"]) != len(click["labels"])
                or 1 not in click["labels"]
            ):
                raise ValueError(
                    "Coordinates and labels must have equal counts and include at least one positive point"
                )
            for xy, label in zip(click["points"], click["labels"]):
                if (
                    len(xy) != 2
                    or not (0 <= xy[0] < w and 0 <= xy[1] < h)
                    or label not in [0, 1]
                ):
                    raise ValueError("Invalid point coordinates or labels")
    return p


def _git(repo, *args):
    # Windows checkout을 WSL에서 읽어도 CRLF만으로 소스 변경을 오인하지 않는다.
    return subprocess.check_output(
        ["git", "-c", "core.autocrlf=true", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def checkpoint_files(root, spec):
    """모델 단계가 사용하는 체크포인트 경로를 수집한다."""
    checkpoint = resolve(root, spec["checkpoint"])
    # SAM3D YAML은 같은 디렉터리에 있는 여러 가중치를 참조한다.
    base = checkpoint.parent if checkpoint.suffix in [".yaml", ".yml"] else checkpoint
    paths = list(base.rglob("*")) if base.is_dir() else [base]
    for key in ["model_config", "mean_params"]:
        if key in spec:
            paths.append(resolve(root, spec[key]))
    return sorted(set(p for p in paths if p.is_file()))


def preflight(root, cfg, ids, probe=True, stages=None):
    """실행 전에 입력 파일, 모델 환경, 재사용할 선행 산출물을 검사한다."""
    errors, checks = [], {}
    selected = tuple(stages) if stages is not None else STAGES
    needed = selected
    lock = MODEL_LOCK  # 검사에 사용할 모델별 소스 커밋은 hoi/settings.py에 정의되어 있다.
    for name, spec in cfg["models"].items():
        if name not in needed:
            continue
        repo = resolve(root, spec["repo"])
        try:
            commit = _git(repo, "rev-parse", "HEAD")
            if commit != lock[name]["commit"] or _git(
                repo, "diff", "HEAD", "--name-only"
            ):
                errors.append(
                    f"{name}: model source differs from MODEL_LOCK in hoi/settings.py or has local changes"
                )
            checks[name] = {"commit": commit}
        except (OSError, subprocess.CalledProcessError):
            errors.append(f"{name}: model repository is missing ({repo})")
        p = resolve(root, spec["checkpoint"])
        if (
            not p.exists()
            or (p.is_file() and p.stat().st_size == 0)
            or (p.is_dir() and not any(p.rglob("*.pth")) and not any(p.rglob("*.pt")))
        ):
            errors.append(f"{name}: checkpoint or configuration is missing ({p})")
        for key in ["model_config", "mean_params"]:
            if key in spec and not resolve(root, spec[key]).is_file():
                errors.append(f"{name}: missing {key}")
        if name == "foundationpose" and p.resolve() != (repo / "weights").resolve():
            errors.append(
                "The FoundationPose API reads repo/weights. Set the checkpoint path accordingly"
            )
        if probe and name in selected:
            executable = model_python(spec)
            modules = {
                "sam3": ["torch", "sam3"],
                "moge": ["torch", "moge"],
                "haptic": ["torch", "pytorch3d", "omegaconf", "smplx"],
                "sam3d": [
                    "torch",
                    "sam3d_objects",
                    "kaolin",
                    "fast_simplification",
                    "rtree",
                ],
                "foundationpose": ["torch", "nvdiffrast", "warp"],
            }[name]
            code = (
                "import importlib.util,json,torch; "
                f'print(json.dumps({{"modules":{{m:importlib.util.find_spec(m) is not None for m in {modules!r}}},'
                '"cuda":torch.cuda.is_available(),"torch":torch.__version__,"python":__import__("sys").executable}))'
            )
            try:
                env = os.environ.copy()
                env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
                result = subprocess.run(
                    [executable, "-c", code],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
                info = json.loads(result.stdout.strip().splitlines()[-1])
                checks.setdefault(name, {})["environment"] = info
                if not all(info["modules"].values()) or (
                    cfg["device"].startswith("cuda") and not info["cuda"]
                ):
                    errors.append(f"{name}: runtime environment is not ready ({info})")
            except subprocess.CalledProcessError as exc:
                # native DLL 충돌과 누락 모듈의 실제 원인을 숨기지 않는다.
                detail = (exc.stderr or exc.stdout or str(exc)).strip()
                detail = "\n".join(detail.splitlines()[-8:])[-2000:]
                checks.setdefault(name, {})["probe_error"] = {
                    "python": executable,
                    "returncode": exc.returncode,
                    "detail": detail,
                }
                errors.append(
                    f"{name}: Python environment check failed ({executable}, exit={exc.returncode}): {detail}"
                )
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append(
                    f"{name}: could not check the Python environment ({executable}): {exc}"
                )
    if (
        any(s in needed for s in ("haptic", "postprocess"))
        and not (resolve(root, cfg["paths"]["mano"]) / "MANO_RIGHT.pkl").is_file()
    ):
        errors.append(
            "Missing mano_models/MANO_RIGHT.pkl. Download it from the official site with your account"
        )
    if probe and "postprocess" in selected:
        code = (
            "import json,sys,torch,smplx,trimesh,scipy,rtree,fast_simplification; "
            'print(json.dumps({"python":sys.executable,"torch":torch.__version__,"cuda":torch.cuda.is_available()}))'
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            info = json.loads(result.stdout.strip().splitlines()[-1])
            checks["postprocess"] = {"environment": info}
            if cfg["device"].startswith("cuda") and not info["cuda"]:
                errors.append("postprocess: CUDA-enabled PyTorch is unavailable in the shared environment")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            detail = getattr(exc, "stderr", None) or str(exc)
            errors.append(f"postprocess: shared environment check failed: {detail[-2000:]}")
    for video_id in ids:
        try:
            directory = resolve(root, cfg["paths"]["data"]) / video_id
            frames = frame_paths(directory / "frames")
            if video_id in FRAME_COUNTS and len(frames) != FRAME_COUNTS[video_id]:
                raise ValueError(
                    f"Frame count does not match the official video ID: expected {FRAME_COUNTS[video_id]} frames for {video_id}"
                )
            if any(s in needed for s in ("sam3", "sam3d")):
                prompt_path = prompt_file(directory)
                if not prompt_path.is_file():
                    raise ValueError(
                        f"Missing point prompts for {video_id}: expected main/prompts/{video_id}.json or {prompt_path}"
                    )
                read_prompts(prompt_path, frames)
            checks[video_id] = {"frames": len(frames)}
            cache = resolve(root, cfg["paths"]["cache"]) / video_id
            for parent in sorted(
                {parent for stage in selected for parent in DEPENDENCIES[stage]}
            ):
                if parent not in selected:
                    expected = outputs(root, cfg, cache, parent, video_id, len(frames))
                    missing = [str(p) for p in expected if not p.is_file()]
                    if missing:
                        errors.append(
                            f"{video_id}: missing prerequisite output from {parent}: {missing[0]} ({len(missing)} missing). Run the {parent} stage first"
                        )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{video_id}: {exc}")
    return {
        "ready": not errors,
        "errors": errors,
        "checks": checks,
        "stages": list(selected),
    }


def fingerprint(
    root, cfg, frames, prompt_path, environment=None, stage=None, hash_cache=None
):
    """단계의 소스와 설정, 입력으로 캐시 재사용 판정에 쓸 지문을 만든다."""
    selected = STAGES if stage is None else (stage,)
    paths = [
        *frames,
        *sorted({p for name in selected for p in stage_sources(root, name)}),
    ]
    if any(s in selected for s in ("haptic", "postprocess")):
        paths.append(resolve(root, cfg["paths"]["mano"]) / "MANO_RIGHT.pkl")
    prompts = None
    if any(s in selected for s in ("sam3", "sam3d")):
        data = json.loads(prompt_path.read_text(encoding="utf-8"))
        prompts = (
            data
            if stage is None
            else (
                {"hand": data["hand"], "object": data["object"]}
                if stage == "sam3"
                else {"representative_frame": data["representative_frame"]}
            )
        )
    memo = hash_cache if hash_cache is not None else {}

    def hashed(path):
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key not in memo:
            memo[key] = sha256(path)
        return memo[key]

    model_info = {}
    for name, spec in cfg["models"].items():
        if name not in selected:
            continue
        model_info[name] = {
            "commit": _git(resolve(root, spec["repo"]), "rev-parse", "HEAD"),
            "weights": {str(p): hashed(p) for p in checkpoint_files(root, spec)},
        }
    stage_config = {k: v for k, v in cfg.items() if k not in ("models", "optimization")}
    stage_config["models"] = {k: v for k, v in cfg["models"].items() if k in selected}
    if "postprocess" in selected:
        stage_config["optimization"] = cfg["optimization"]
    payload = {
        "stage": stage,
        "config": stage_config,
        "models": model_info,
        "environment": environment,
        "prompts": prompts,
        "files": {str(p): hashed(p) for p in paths},
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest, payload


def verified_dependency(
    root, cfg, cache, stage, video_id, frames, prompt_path, hash_cache, verified
):
    """완료 표식, 출력 무결성, 현재 입력 및 선행 연결을 재귀적으로 검증한다."""
    if stage in verified:
        return verified[stage]
    expected = outputs(root, cfg, cache, stage, video_id, len(frames))
    if any(not p.is_file() for p in expected):
        raise RuntimeError(
            f"{video_id}: missing prerequisite output from {stage}. Run the {stage} stage first"
        )
    manifest = read_manifest(cache / f"{stage}.manifest.json")
    if not outputs_intact(manifest, expected):
        raise RuntimeError(
            f"{video_id}: prerequisite {stage} failed completion or integrity checks. Run the {stage} stage first"
        )
    dependencies = {
        parent: verified_dependency(
            root,
            cfg,
            cache,
            parent,
            video_id,
            frames,
            prompt_path,
            hash_cache,
            verified,
        )
        for parent in DEPENDENCIES[stage]
    }
    digest, _ = fingerprint(
        root,
        cfg,
        frames,
        prompt_path,
        manifest.get("environment"),
        stage=stage,
        hash_cache=hash_cache,
    )
    identity = stage_identity(digest, dependencies)
    if manifest.get("fingerprint") != identity:
        raise RuntimeError(
            f"{video_id}: inputs, source, or dependencies changed for {stage}. Run the {stage} stage first"
        )
    result = {"outputs": manifest["outputs"]}
    verified[stage] = result
    return result


def outputs(root, cfg, cache, stage, video_id, f):
    """단계 완료 시 존재해야 하며 매니페스트로 추적할 파일을 열거한다."""
    if stage == "sam3":
        return [
            cache / stage / target / f"{i:06d}.png"
            for target in ["hand", "object", "hand_fit", "hand_crop"]
            for i in range(f)
        ] + [cache / stage / name for name in ("hand_fit.json", "hand_crop.json")]
    if stage == "moge":
        return [
            cache / stage / folder / f"{i:06d}.npz"
            for folder in ("", "raw")
            for i in range(f)
        ] + [
            cache / stage / name
            for name in (
                "K.npy",
                "K_per_frame.npy",
                "normalization.npz",
                "normalization.json",
            )
        ]
    if stage == "haptic":
        return [
            cache / stage / "hand.npz",
            cache / stage / "camera.json",
            cache / stage / "camera.npz",
            cache / stage / "uncalibrated_hand.npz",
        ]
    if stage == "sam3d":
        return [
            cache / stage / name
            for name in ("object.glb", "object_raw.glb", "mesh_preparation.json")
        ]
    if stage == "foundationpose":
        return [cache / stage / name for name in ("object.npz", "tracking.json")]
    if stage != "postprocess":
        raise ValueError(f"Unknown stage: {stage}")
    # 단일 최적화는 결과 디렉터리에 영상별 JSON·GLB 한 쌍을 직접 내보낸다.
    return [
        resolve(root, cfg["paths"]["results"]) / f"{video_id}.{ext}"
        for ext in ("json", "glb")
    ]


def run(root, cfg, ids, force=False, stages=None):
    """의존 단계와 캐시 무결성을 검사하면서 선택한 영상들을 단계별로 처리한다."""
    ids = tuple(ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate video IDs would write to the same output path")
    selected = tuple(stages) if stages is not None else STAGES
    report = preflight(root, cfg, ids, stages=selected)
    if not report["ready"]:
        raise RuntimeError(
            "Preflight checks failed:\n- " + "\n- ".join(report["errors"])
        )
    videos = []
    for video_id in ids:
        directory = resolve(root, cfg["paths"]["data"]) / video_id
        frames = frame_paths(directory / "frames")
        cache = resolve(root, cfg["paths"]["cache"]) / video_id
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "preflight.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        prompt_path = prompt_file(directory)
        context = {
            "root": str(root),
            "video_id": video_id,
            "frames": str(directory / "frames"),
            "cache": str(cache),
            "config": cfg,
            "prompts": (
                read_prompts(prompt_path, frames)
                if any(s in selected for s in ("sam3", "sam3d"))
                else {}
            ),
        }
        context["force"] = force
        context_path = cache / "context.json"
        context_path.write_text(
            json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        videos.append(
            {
                "id": video_id,
                "cache": cache,
                "frames": frames,
                "prompt": prompt_path,
                "context": context_path,
                "provenance": {},
            }
        )

    # 한 단계의 모든 영상을 끝내고 다음 모델로 넘어간다. 캐시만 사용하면 worker도 열지 않는다.
    for stage in selected:
        executable = (
            sys.executable
            if stage == "postprocess"
            else model_python(cfg["models"][stage])
        )

        def process_video(worker, video, hash_cache):
            """영상 하나의 캐시를 확인하고 실행이 끝난 뒤 산출물 해시와 완료 기록을 저장한다."""
            video_id, cache, frames = video["id"], video["cache"], video["frames"]
            prompt_path, context_path = video["prompt"], video["context"]
            provenance = video["provenance"]
            manifest = cache / f"{stage}.manifest.json"
            expected = outputs(root, cfg, cache, stage, video_id, len(frames))
            old = read_manifest(manifest)
            dependencies = {}
            verified = {}
            for parent in DEPENDENCIES[stage]:
                dependencies[parent] = verified_dependency(
                    root,
                    cfg,
                    cache,
                    parent,
                    video_id,
                    frames,
                    prompt_path,
                    hash_cache,
                    verified,
                )
            # 해당 단계의 실행 환경과 직접 입력 파일만 확인한다.
            environment = (
                report["checks"]
                .get(stage, {})
                .get("environment", old.get("environment"))
            )
            digest, payload = fingerprint(
                root,
                cfg,
                frames,
                prompt_path,
                environment,
                stage=stage,
                hash_cache=hash_cache,
            )
            stage_digest = stage_identity(digest, dependencies)
            record_provenance(cache, provenance, stage, payload, dependencies)
            if (
                not force
                and old.get("fingerprint") == stage_digest
                and outputs_intact(old, expected)
            ):
                print(f"{video_id}: reusing {stage} cache", flush=True)
                return
            # 시작 전에 이전 성공 표식을 지워 중도 실패한 결과의 재사용을 방지한다.
            if manifest.exists():
                manifest.unlink()
            print(f"{video_id}: running {stage}", flush=True)
            log_path = cache / f"{stage}.log"
            log_path.write_text("", encoding="utf-8")
            try:
                execution = worker.execute(context_path)
            except (OSError, RuntimeError) as exc:
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\nWorker failed: {exc}\n")
                raise RuntimeError(
                    f"{video_id}: stage {stage} failed. See {log_path}\n{exc}"
                ) from exc
            if not all(p.is_file() for p in expected):
                raise RuntimeError(f"Missing output from stage {stage}")
            if stage == "postprocess":
                validate(expected[0], resolve(root, cfg["paths"]["mano"]), len(frames))
            entry = {
                "manifest_version": 2,
                "stage": stage,
                "fingerprint": stage_digest,
                "environment": environment,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "execution": execution,
                "outputs": {str(p): sha256(p) for p in expected},
            }
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(entry, indent=2), encoding="utf-8")
            temporary.replace(manifest)
            if stage == "postprocess":
                evidence = cache / "postprocess/visible_footprint"
                if evidence.is_dir():
                    shutil.copy2(manifest, evidence / "manifest.json")
                    shutil.copy2(log_path, evidence / "execution.log")

        run_stage_workers(executable, root, stage, cfg["seed"], videos, process_video)


def run_stage_workers(executable, root, stage, seed, videos, process_video):
    """각 단계를 순서대로 실행한다."""
    if not videos:
        return
    hash_cache = {}
    with StageWorker(executable, root, stage, seed) as worker:
        for video in videos:
            process_video(worker, video, hash_cache)


class StageWorker:
    """같은 단계의 영상을 순서대로 전송하며 완료 즉시 부모가 manifest를 확정한다."""

    def __init__(self, executable, root, stage, seed):
        self.executable, self.root, self.stage, self.seed = (
            executable,
            root,
            stage,
            seed,
        )
        self.process = None

    def __enter__(self):
        return self

    def execute(self, context):
        """작업 프로세스에 실행 문맥을 보내고 해당 요청의 완료 응답을 기다린다."""
        if self.process is None:
            env = os.environ.copy()
            env.update(PYTHONIOENCODING="utf-8", PYTHONHASHSEED=str(self.seed))
            self.process = subprocess.Popen(
                [
                    self.executable,
                    str(self.root / "main/worker.py"),
                    "--stage",
                    self.stage,
                    "--batch",
                ],
                cwd=self.root,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        self.process.stdin.write(json.dumps({"context": str(context)}) + "\n")
        self.process.stdin.flush()
        startup = []
        for line in self.process.stdout:
            if line.startswith(PREFIX):
                response = json.loads(line[len(PREFIX) :])
                if response.get("context") != str(context):
                    raise RuntimeError("Worker response does not match the requested video path")
                if not response["ok"]:
                    raise RuntimeError(response["error"])
                return response
            startup.append(line)
            startup = startup[-40:]
        raise RuntimeError(
            "Worker exited without a completion response:\n" + "".join(startup)
        )

    def __exit__(self, exc_type, exc, tb):
        if self.process is None:
            return
        process = self.process
        try:
            if exc_type is not None:
                process.terminate()
            # communicate는 종료 중 외부 모델의 출력도 배출하여 pipe 교착을 피한다.
            process.stdin.close()
            process.stdin = None
            process.communicate(timeout=30)
        except (subprocess.TimeoutExpired, OSError):
            process.kill()
            process.communicate()
        finally:
            if process.stdout is not None:
                process.stdout.close()
        if exc_type is None and process.returncode:
            raise RuntimeError(
                f"{self.stage} worker cleanup failed with exit code {process.returncode}"
            )
