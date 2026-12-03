"""Bound effects of using the observable sign of the physically available correction."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e572 import grouped

control = grouped.authority
PROJECT = "e573_direction_information"


def directions(root, seed, stage, world):
    folder = f"s{seed}"
    days, member, code, _, state, _, _ = control.dose.program(root, folder, stage, world)
    rows = np.flatnonzero(state["neighbors"] > 0)
    t = 15 + 6*((code[rows]-1)//3)
    prefix = state["at45"][rows] % 2
    with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
        assert np.array_equal(f["day"], days) and np.array_equal(f["member"], member)
        lo, hi, base = f["actions"][1+prefix, rows][:, [0,1,4]].T
    with np.load(root/"e541_feedback_magnitude"/folder/f"{stage}_{world}_full.npz") as f:
        b, goal, candidate = f["audit"][rows, t].T
    desired = control.dose.pi.limits(b, goal, "both")
    usable = control.dose.pi.inside(candidate-b, desired-b)
    np.testing.assert_array_equal(b, base)
    signal = np.sign((hi-base)+(lo-base))
    np.testing.assert_array_equal(signal, np.sign(np.where(usable, candidate-b, 0.)))
    signs = np.zeros(len(days), int)
    signs[rows] = signal.astype(int)
    return signs


def compute(root, seed):
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    values, choices, physical = [], [], []
    for stage in ("fit", "check"):
        worlds = control.dose.pi.WORLDS
        cases = [grouped.load_run(root, seed, stage, w) for w in worlds]
        day, member = cases[0][:2]
        n = len(day)
        ids = np.unique(day, return_inverse=True)[1]
        for c in cases:
            np.testing.assert_array_equal(c[0], day)
            np.testing.assert_array_equal(c[1], member)
        signs = np.stack([directions(root, seed, stage, w) for w in worlds])
        effects = np.zeros((27, 2*n, 4, 4))
        for w, c in enumerate(cases):
            effects[:, w*n:(w+1)*n, 2*w:2*w+2] = c[-1]
        strata = {"day": np.tile(ids, 2), "sign": signs.ravel(), "day_sign": 3*np.tile(ids, 2)+signs.ravel()+1}
        scores = {}
        for mode, groups in strata.items():
            score, picks = grouped.solve(effects, groups)
            scores[mode] = score
            values.append(dict(seed=seed, stage=stage, mode=mode, water=np.isfinite(score),
                               saving=score if np.isfinite(score) else np.nan, half=score >= .5-1e-8))
            if picks is None:
                continue
            audits = []
            for w, (world, (_, _, menu, paths, neutral, _)) in enumerate(zip(worlds, cases)):
                labels = picks[w*n:(w+1)*n]
                rr = np.arange(n)
                trace = paths[menu[labels, rr], rr]
                audits.extend(control.budget.measures(trace, neutral, dict(seed=seed, stage=stage, world=world, mode=mode)))
                choices.extend(dict(seed=seed,stage=stage,world=world,mode=mode,day=d,member=m,sign=s,program=p)
                               for d,m,s,p in zip(day,member,signs[w],labels))
            assert all(v["water"] for v in audits)
            np.testing.assert_allclose(score, min(v["saving"] for v in audits), atol=2e-7, rtol=0)
            physical.extend(audits)
        ref = pd.read_csv(grouped.HERE/"bounds.csv").query("seed==@seed and stage==@stage and scope=='day'").iloc[0]
        np.testing.assert_allclose(scores["day"], ref.saving if ref.water else -np.inf, atol=2e-7, rtol=0)
        assert scores["day_sign"]+2e-7 >= max(scores["sign"], scores["day"])
        print(seed, stage, scores, flush=True)
    for name, records in (("bounds",values), ("assignments",choices), ("metrics",physical)):
        pd.DataFrame(records).to_csv(dest/f"{name}.csv", index=False)


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("--seed", type=int, choices=range(10, 15))
    args = arg.parse_args()
    if args.seed is not None:
        compute(args.root, args.seed)
    else:
        for name in ("bounds", "assignments", "metrics"):
            pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv")
                       for s in range(10, 15)]).to_csv(HERE/f"{name}.csv", index=False)
