"""Train on neutral-first data and choose the remaining direction after one observed transition."""
import argparse
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e393"))
import choose
import collect

report_spec = importlib.util.spec_from_file_location("probe_report", HERE.parent / "e393/report.py")
report = importlib.util.module_from_spec(report_spec)
report_spec.loader.exec_module(report)

COSTS = "e395_neutral_costs"
POLICY = "e395_neutral_policy"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    if args.seed is None:
        report.run(args.root, range(10, 15), HERE, prefix="off", project=POLICY)
    else:
        collect.collect(args.root, args.seed, prefix="off", project=COSTS)
        choose.run(args.root, args.seed, prefix="off", cost_project=COSTS, project=POLICY)
