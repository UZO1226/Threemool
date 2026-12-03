"""Restrict dates eligible for terminal air exceptions, retaining all evaluation dates."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e561 import filters

rp = filters.rp
PROJECT = "e564_terminal_exception_dates"


def run(root, seed):
    study = rp.first.pi.HistoricalStudy(seed, root/rp.first.PROJECT)
    cases = [rp.available.add_direction(root, study, seed, "fit", w)[0] for w in rp.WORLDS]
    with np.load(root/filters.info.PROJECT/f"s{seed}"/"fit.npz") as f:
        routes, truth = f["routes"][:, :9], f["truth"][:9]
        days, members = f["day"], f["member"]
    volumes = []
    for case in cases:
        np.testing.assert_array_equal(days, case[0])
        np.testing.assert_array_equal(members, case[1])
        data = rp.summarize(*case[:3], case[5], case[6])
        volumes.append(data.neutral[:, :, 0])
    masks = filters.flags(truth, np.stack(volumes, axis=1))
    water, weak = masks["water"], masks["weak_air"]
    dates = np.unique(days)
    target = days == "2021-07-15"
    assert target.sum() == 5 and len(dates) == 12
    groups = [("all", "", np.ones(len(days), bool)), ("none", "", np.zeros(len(days), bool)),
              ("ban_date", "2021-07-15", ~target),
              ("ban_member3", "2021-07-15", ~(target & (members == 3)))]
    groups.extend(("only_date", date, days == date) for date in dates)
    counts, records, details = {}, [], []
    for mode, date, allowed in groups:
        eligible = water & (weak | allowed[None, :, None])
        arms = np.where(eligible[None], routes, routes[:, :, :, :1])
        problem = filters.Allocation(cases, arms, {"air": weak | ~eligible})
        k, pick = problem.solve(problem.bad["air"])
        counts[mode, date] = k
        if mode == "ban_date":
            options = arms.transpose(0, 1, 3, 2).reshape(2, 27, len(days))
            value, _ = rp.first.space.selection.evaluate(cases, options, range(27), True)
            assert (value >= .5-1e-8) == (k is not None)
        records.append(dict(seed=seed, mode=mode, date=date, feasible=k is not None, minimum=k,
                            evaluated=len(days), eligible_rows=int(allowed.sum())))
        if pick is not None:
            for i in pick[problem.bad["air"][pick]]:
                p, r, f = problem.prefix[i], problem.row[i], problem.final[i]
                assert water[p,r,f] and not weak[p,r,f] and allowed[r]
                details.append(dict(seed=seed, mode=mode, date=date, day=days[r], member=members[r], prefix=p, flag=f))
    assert counts["all", ""] == 1 and counts["none", ""] is None
    single = counts["only_date", "2021-07-15"]
    assert single == 1
    if counts["ban_date", "2021-07-15"] is None:
        assert all(counts["only_date", d] is None for d in dates if d != "2021-07-15")
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(dest/"availability.csv", index=False)
    pd.DataFrame(details).to_csv(dest/"witness.csv", index=False)
    print(seed, "all dates retained, original exceptions and restricted allocation audited", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=(10, 11))
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed)
    else:
        for name in ("availability", "witness"):
            pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in (10, 11)]).to_csv(HERE/f"{name}.csv", index=False)
