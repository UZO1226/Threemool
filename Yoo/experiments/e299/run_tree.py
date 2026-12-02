"""Run and verify the paired period and leaf allocation rules using frozen physical controls."""
import argparse
from pathlib import Path
import sys

from daily_water import summarize_water
from period_tree import METHODS, plans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e298"))
from run_days import STAGES, run, save_complete
from results import summarize

PROJECT = "e299_period_tree"


def main(project=PROJECT, methods=METHODS, planner=plans, validate=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    cmd = p.add_subparsers(dest="action", required=True)
    operate = cmd.add_parser("operate")
    operate.add_argument("stage", choices=STAGES)
    operate.add_argument("seed", type=int, choices=range(10, 15))
    report = cmd.add_parser("report")
    report.add_argument("--historical", action="store_true")
    args = p.parse_args()
    if args.action == "operate":
        frame = run(args.root, args.seed, args.stage, project=project, methods=methods, planner=planner)
        if validate is not None:
            validate(args.root, args.seed, args.stage)
        print(frame.to_string(index=False), flush=True)
    else:
        stages = ("fit", "check") if args.historical else STAGES
        metrics, verdict = summarize(args.root, stages, project=project, methods=methods)
        daily = summarize_water(args.root, project, metrics)
        prefix = "historical_" if args.historical else ""
        for name, table in (("metrics", metrics), ("daily_water", daily), ("verdict", verdict)):
            save_complete(table, args.root / project / (prefix + name + ".csv"))
        print(verdict.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
