"""Run both 45-minute commands through the same operating 60-minute decision rule."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e516"))
import option

PROJECT = "e519_fixed_later_policy"


class Study(option.Study):
    project = PROJECT
    methods = ("low","high")

    def direction(self, method, stage, date, bit, parent, x, masks, eligible, events, default_h):
        return int(method == "high")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    Study(a.root,a.seed,a.pilot).run(a.pilot)
