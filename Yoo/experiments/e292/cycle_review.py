"""Audit the three registered controller comparisons and all seven calendar offsets."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e289"))
from cycle_summary import summarize

CONTROLS = {
    "e290_single_profile": dict(wait_value="greedy", greedy="fixed", fixed="fixed", clairvoyant="wait_value"),
    "e291_common_schedule": dict(neighbors_common="neighbors_average", neighbors_average="uniform_common",
                                 uniform_common="uniform_common", common_oracle="neighbors_common",
                                 world_oracle="common_oracle"),
    "e292_calendar_coverage": dict(rotated_0="weekday_0", weekday_0="weekday_0", all_84="rotated_0"),
}


def check_pairing(root, seeds):
    keys = ["seed", "stage", "world"]
    values = ["air", "nh", "do", "mean_nh4", "saving_pct", "basic", "strong"]
    for seed in seeds:
        parent = pd.read_csv(root / f"e291_common_schedule/s{seed}/metrics.csv")
        child = pd.read_csv(root / f"e292_calendar_coverage/s{seed}/metrics.csv")
        a = parent.loc[parent.method == "neighbors_common"].set_index(keys).sort_index()
        b = child.loc[child.method == "weekday_0"].set_index(keys).sort_index()
        pd.testing.assert_frame_equal(a[values], b[values], check_exact=True)
    folder = root / "e292_calendar_coverage"
    m = pd.concat([pd.read_csv(folder / f"s{s}/rotation_metrics.csv") for s in seeds])
    indexed = m.set_index(["seed", "method", "stage", "world"]).sort_index()
    names = [f"{kind}_{i}" for kind in ("rotated", "weekday") for i in range(7)] + ["all_84"]
    expected = pd.MultiIndex.from_product([sorted(seeds), sorted(names), ["check", "early", "fit", "late"],
                                           ["raw", "refit"]], names=indexed.index.names)
    pd.testing.assert_index_equal(indexed.index, expected)
    counts = indexed.strong.groupby(level=["seed", "method"]).all().groupby(level="method").sum()
    paired = pd.DataFrame([dict(offset=i, rotated=counts[f"rotated_{i}"], weekday=counts[f"weekday_{i}"])
                           for i in range(7)])
    paired["difference"] = paired.rotated - paired.weekday
    if sorted(seeds) == list(range(10, 15)):
        stored = pd.read_csv(folder / "paired_offsets.csv")
        pd.testing.assert_frame_equal(stored, paired)
    return paired


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=range(10, 15), default=range(10, 15))
    args = p.parse_args()
    paired = check_pairing(args.root, args.seeds)
    summary = summarize(args.root, args.seeds, CONTROLS)
    print(summary.to_csv(index=False), end="")
    print(paired.to_csv(index=False), file=sys.stderr, end="")
