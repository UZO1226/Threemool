"""Remove actual third-high opportunities from a frozen feasible calendar."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e505"))
import capacity

info = capacity.info


def totals(trace):
    air, ammonia, oxygen = trace.T
    return np.array([.25*air.sum(), 15*(ammonia > 4).sum(), 15*(oxygen > 2).sum(), ammonia.sum()])


def run(root, seed, stage, records):
    detail, period, per_day, calendars = [], [], [], []
    n = int(records.query("world=='raw'").shape[0])
    assert n == 60
    cases, original, clipped, changes = [], [], [], []
    for world in capacity.WORLDS:
        c = info.read(root, seed, stage, world, masks=np.arange(16))
        day, member, code = c[:3]
        own = records.query("world==@world").sort_values(["day", "member"])
        np.testing.assert_array_equal(own.day, day)
        np.testing.assert_array_equal(own.member, member)
        with np.load(root / "e496_cross_policy_costs" / f"s{seed}" / f"{stage}_{world}_close.npz") as f:
            full = capacity.menus(f["mask"], 3)
        directive = own.directive.to_numpy()
        rows = np.arange(n)
        high = full[rows, directive]
        np.testing.assert_array_equal(high, own["mask"])
        two = np.where(directive > 8, directive-8, directive)
        low = full[rows, two]
        valid = (code > 0) & (low != high)
        for i in np.flatnonzero(valid):
            mask = int(high[i])
            last = mask.bit_length()-1
            assert mask.bit_count() == 3 and low[i] == mask ^ (1 << last)
            start = 14 + 6*((code[i]-1)//3)
            t = start+last
            before, after = c[5][high[i], i], c[5][low[i], i]
            np.testing.assert_array_equal(before[:t], after[:t])
            ctx = dict(seed=seed, stage=stage, world=world, day=day[i], member=member[i],
                       step=t, mask=mask, hold=own.iloc[i].hold, increase=own.iloc[i].increase)
            ph = {}
            for name, a, b in (("third", t, t+1), ("remaining", t+1, start+4),
                               ("return", start+4, 95), ("overnight", 95, 120)):
                diff = totals(after[a:b])-totals(before[a:b])
                ph[name] = diff
                detail.append(dict(**ctx, phase=name, air_m3=diff[0], nh_min=diff[1], do_min=diff[2],
                                   nh_sum=diff[3], steps=b-a))
            for end in (95, 120):
                summed = ph["third"]+ph["remaining"]+ph["return"]
                if end == 120:
                    summed += ph["overnight"]
                summed[3] /= end
                pair = info.assign.raw.measures(np.stack([after[:end], before[:end]]))
                np.testing.assert_allclose(summed, pair[0]-pair[1], rtol=0, atol=1e-8)
        cases.append(c)
        original.append(high)
        clipped.append(low)
        changes.append(valid)
    np.testing.assert_array_equal(cases[0][0], cases[1][0])
    eligible = np.flatnonzero(np.any(changes, axis=0))
    assert len(eligible) == records.groupby(["day","member"]).nominal.any().sum()
    for k in range(len(eligible)+1):
        for cut in combinations(eligible, k):
            labels = ",".join(f"{day[i]}/{member[i]}" for i in cut) or "none"
            ctx = dict(seed=seed, stage=stage, removed=k, members=labels)
            all_period, all_days = True, True
            for wi, world in enumerate(capacity.WORLDS):
                c = cases[wi]
                pick = original[wi].copy()
                for i in cut:
                    pick[i] = clipped[wi][i]
                tr = c[5][pick, np.arange(n)]
                for end in (95, 120):
                    off, out = [info.assign.raw.measures(v[:, :end]) for v in (c[6], tr)]
                    delta = out-off
                    avg = delta.mean(0)
                    saving = -100*avg[0]/off[:, 0].mean()
                    ok = saving >= .5-1e-9 and (avg[1:] <= info.LIMIT[1:]+1e-9).all()
                    all_period &= ok
                    period.append(dict(**ctx, world=world, end=end, saving_pct=saving, nh_min=avg[1],
                                       do_min=avg[2], mean_nh=avg[3], passed=ok))
                    for d in np.unique(day):
                        v = delta[day == d].mean(0)
                        safe = (v[1:] <= info.LIMIT[1:]+1e-9).all()
                        all_days &= safe
                        per_day.append(dict(**ctx, world=world, end=end, day=d, air_m3=v[0],
                                            nh_min=v[1], do_min=v[2], mean_nh=v[3], safe=safe))
            assert (all_period and all_days) == (k == 0)
            calendars.append(dict(**ctx, period=all_period, daily=all_days))
    return detail, period, per_day, calendars


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    witness = pd.read_csv(HERE.parent / "e507" / "witness.csv").query("mode=='nominal'")
    allowed = pd.read_csv(HERE.parent / "e507" / "bounds.csv").query("mode=='nominal' and feasible")
    assert set(zip(allowed.seed, allowed.stage)) == set(witness.groupby(["seed","stage"]).groups)
    tables = ([], [], [], [])
    for (seed, stage), group in witness.groupby(["seed","stage"]):
        if args.pilot and (seed, stage) != (12, "check"):
            continue
        for dest, data in zip(tables, run(args.root, seed, stage, group)):
            dest.extend(data)
        print(seed, stage, "verified", flush=True)
    if not args.pilot:
        for name, data in zip(("phases", "period", "days", "calendars"), tables):
            pd.DataFrame(data).to_csv(HERE / f"{name}.csv", index=False)
