"""Count historical dates with a beneficial DO response to an identical suffix contrast."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e513"))
import sequence as seq

ROOT_PAIRS = "e520_suffix_cost_contrasts"
PROJECT = "e521_historical_do_support"


class Study(seq.Study):
    project = PROJECT


def measured_states(case, plan, prefix):
    step = 15 + 6 * ((case.code - 1) // 3)
    states = {}
    for t in np.unique(step[case.code > 0]):
        rows = np.flatnonzero((case.code > 0) & (step == t))
        x45, _, before = seq.fb.observed_prefix(case, rows, t, plan)
        bits = prefix[rows]
        assert np.array_equal(bits % 2, plan[rows] % 2)
        flow = case.paths[bits, rows, t, 0]
        x = seq.later_features(x45, flow, before, case.sensors[3 + bits, rows])["water"]
        states.update(zip(zip(case.day[rows], case.member[rows]), x))
    return states


def evaluate(root, seed, stage_only=None):
    study = Study(root, seed, False)
    folder = f"s{seed}"
    pairs = pd.read_csv(root / ROOT_PAIRS / folder / "pairs.csv").query("method=='baseline'")
    out = []
    for (stage, world), group in pairs.groupby(["stage", "world"]):
        if stage_only and stage != stage_only:
            continue
        name = f"{stage}_{world}"
        case = seq.fb.planner.prior.load(root, seed, stage, world)
        with np.load(root / "e496_cross_policy_costs" / folder / f"{name}_close.npz") as f:
            plan = f["mask"]
        with np.load(root / ROOT_PAIRS / folder / f"{name}_baseline.npz") as f:
            for k in ("day", "member"):
                np.testing.assert_array_equal(f[k], getattr(case, k))
            prefix = f["mask"] % 4
        states = measured_states(case, plan, prefix)
        test = np.array(study.study.dates[stage], dtype="datetime64[D]")
        banned = np.unique(np.r_[test-1, test, test+1])
        for (day, member, anchor), rows in group.groupby(["day", "member", "anchor"]):
            date = np.datetime64(day, "D")
            bank = study.later[world, anchor % 4]
            masks = seq.MASKS[seq.MASKS % 2 == anchor % 2]
            keep = (bank.days + 1 < date) & ~np.isin(bank.days, banned)
            near, _ = study.neighbors(bank, "water", date, stage, states[day, member])
            assert len(near) and keep[near].all()
            for r in rows.itertuples():
                assert r.mask % 4 == anchor % 4
                a, b = np.searchsorted(masks, [r.mask, anchor])
                end = (95, 120).index(r.end)
                difference = bank.delta[:, a, end, 2] - bank.delta[:, b, end, 2]
                np.testing.assert_allclose(difference[near].mean(), r.pred_do, rtol=0, atol=1e-8)
                better_days = np.unique(bank.days[keep & (difference < 0)])
                near_any = int(np.isin(bank.days[near], better_days).sum())
                near_rep = int((difference[near] < 0).sum())
                assert 0 <= near_rep <= near_any <= len(better_days)
                out.append(dict(seed=seed, stage=stage, world=world, day=day, member=member,
                                anchor=anchor, mask=r.mask, end=r.end, do=r.do, air=r.air,
                                days=len(np.unique(bank.days[keep])), improved_days=len(better_days),
                                near_days=len(near), near_any=near_any, near_rep=near_rep))
    result = pd.DataFrame(out)
    expected = pairs if stage_only is None else pairs[pairs.stage == stage_only]
    assert len(result) == len(expected)
    if stage_only is None:
        result.to_csv(study.study.out / "support.csv", index=False)
    return result


def collect(root):
    data = pd.concat([pd.read_csv(root / PROJECT / f"s{s}" / "support.csv") for s in range(10, 15)])
    data["response"] = np.select([data["do"] < 0, data["do"] > 0], ["better", "worse"], default="same")
    data["history"] = data.improved_days > 0
    data["near_date"] = data.near_any > 0
    data["near_member"] = data.near_rep > 0
    groups = ["seed", "stage", "world", "end", "response"]
    data.groupby(groups).agg(pairs=("mask", "size"), history=("history","sum"),
                             near_date=("near_date","sum"), near_member=("near_member","sum")).to_csv(HERE / "coverage.csv")
    case = data.query("seed==10 and stage=='fit' and world=='refit' and end==120 and do<0")
    case.to_csv(HERE / "seed10_case.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        if args.pilot:
            parser.error("--pilot requires --seed")
        collect(args.root)
    else:
        result = evaluate(args.root, args.seed, "fit" if args.pilot else None)
        print(args.seed, len(result), "paired neighbor averages verified", flush=True)
