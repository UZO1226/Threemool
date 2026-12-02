"""Keep each observer member and each virtual shield member fixed throughout a forecast."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e388"))
PROJECT = "e391_member_paths"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seeds", nargs="*", type=int)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if any(s not in range(10,15) for s in args.seeds):
        p.error("seeds must be in 10..14")
    if args.report:
        from report import report
        report(args.root, list(range(10,15)), HERE, project_name=PROJECT)
    else:
        from forecast_day import run
        for seed in args.seeds or range(10,15):
            run(args.root, seed, project_name=PROJECT, fixed_members=True)
