"""손·물체 복원 파이프라인의 명령행 진입점. 기본 설정은 hoi/settings.py에서 읽는다."""

import argparse
import json
from pathlib import Path
import sys
from hoi.common import VIDEO_IDS, validate
from hoi.pipeline import (
    STAGES,
    DEPENDENCIES,
    read_config,
    preflight,
    run,
    resolve,
    stage_plan,
)


def main():
    """명령행에서 지정한 영상과 단계를 읽어 파이프라인을 실행한다."""
    parser = argparse.ArgumentParser(description="DATA302 hand-object reconstruction")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["all", "stage"],
        default="all",
        help="all: run selected videos by model stage; stage: run one stage",
    )
    parser.add_argument(
        "stage_name", nargs="?", choices=STAGES, help="Stage name for stage mode"
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGES,
        help="Run from this stage to the end in all mode. Prerequisite outputs must already exist",
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Check data, prompts, weights, and runtime environments"
    )
    parser.add_argument(
        "--no-probe", action="store_true", help="Skip environment import checks in --check mode"
    )
    parser.add_argument(
        "--validate", type=Path, help="Validate a result JSON, including a MANO forward pass"
    )
    parser.add_argument(
        "--format-only",
        action="store_true",
        help="Skip the MANO check when using --validate",
    )
    parser.add_argument(
        "--video-ids",
        nargs="+",
        choices=VIDEO_IDS,
        default=list(VIDEO_IDS),
        help="Select videos for development runs. All videos use the same models and configuration",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached outputs and rerun the selected stages",
    )
    parser.add_argument(
        "--list-stages", action="store_true", help="List stages and their direct dependencies"
    )
    args = parser.parse_args()
    if args.list_stages:
        print(json.dumps(DEPENDENCIES, ensure_ascii=False, indent=2))
        return 0
    if (args.mode == "stage") != (args.stage_name is not None):
        parser.error(
            "Specify a single stage with stage sam3, for example. Omit the stage name in all mode"
        )
    if args.from_stage and args.mode != "all":
        parser.error("Use --from-stage only in all mode")
    selected = stage_plan(args.stage_name, start=args.from_stage)
    root = args.root.resolve()
    if args.validate and args.format_only:
        print(json.dumps(validate(args.validate), indent=2))
        return 0
    cfg = read_config(args.config)
    if args.validate:
        print(
            json.dumps(
                validate(
                    args.validate,
                    None if args.format_only else resolve(root, cfg["paths"]["mano"]),
                ),
                indent=2,
            )
        )
        return 0
    if args.check:
        report = preflight(
            root, cfg, args.video_ids, probe=not args.no_probe, stages=selected
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ready"] else 2
    if args.format_only or args.no_probe:
        parser.error("Use --format-only with --validate and --no-probe with --check")
    run(root, cfg, args.video_ids, force=args.force, stages=selected)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
