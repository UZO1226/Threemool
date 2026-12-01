"""Verify the proposed rate change and compare executed closed-loop outcomes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from screen import RAW


def read(path):
    with np.load(path) as f:
        return dict(f)


def daily_outcomes(arm):
    return np.column_stack([.25 * arm["air"].sum(1), 15 * (arm["nh4"] > 4).sum(1),
                            15 * (arm["max_do"] > 2).sum(1)])


def report(root, out):
    bounds = pd.read_csv(out / "limits.csv", float_precision="round_trip").iloc[0]
    source = pd.read_csv(RAW, sep="\t", parse_dates=["DATETIME"]).set_index("DATETIME")
    initial = source.loc[~source.index.normalize().duplicated(), [f"Q_air_{k}" for k in range(1, 6)]]
    initial_air = initial.sum(axis=1, skipna=False)
    initial_air.index = initial.index.strftime("%Y-%m-%d")
    facts = []
    scores = []
    for period, seed, model in product(("early", "late"), range(10, 15), ("raw", "refit")):
        baseline = (root / "e201" / model / f"p108_s{seed}" / "shield_actor_1000.npz" if period == "early"
                    else root / "e260_cross/c108_p108" / model / f"s{seed}_1000.npz")
        full = read(baseline)
        keep = np.isin(full["day"], np.unique(full["day"])[20:])
        selected = {k: v[keep] for k,v in full.items()}
        arms = {a: read(out / period / model / f"s{seed}_{a}.npz") for a in ("up","both")}
        previous = initial_air.loc[selected["day"]].to_numpy()
        arms["original"] = dict(selected, before=selected["proposed_air"], after=selected["proposed_air"],
                                prev=np.column_stack([previous, selected["air"][:,:-1]]))
        for label, log in arms.items():
            np.testing.assert_array_equal(log["day"], selected["day"])
            np.testing.assert_array_equal(log["member"], selected["member"])
            np.testing.assert_array_equal(log["prev"][:, 1:], log["air"][:, :-1])
            np.testing.assert_allclose(log["prev"][:, 0], previous, atol=1e-8, rtol=0)
            assert log["air"].shape == (100,95)
            if label != "original":
                expected = np.minimum(log["before"], log["prev"] + bounds.up)
                if label == "both":
                    expected = np.maximum(expected, log["prev"] - bounds.down)
                np.testing.assert_allclose(log["after"], expected, atol=1e-8, rtol=0)
            facts.append(dict(period=period,seed=seed,model=model,arm=label,n=log["air"].size,
                              capped_up=(log["before"]-log["after"]>1).sum(),
                              capped_down=(log["after"]-log["before"]>1).sum(),
                              mean_shift=np.abs(log["before"]-log["after"]).mean(),
                              mean_executed_change=np.abs(log["air"]-log["prev"]).mean(),
                              air=daily_outcomes(log)[:,0].mean()))
        after = daily_outcomes(arms["both"])
        for label in ("original","up"):
            before = daily_outcomes(arms[label])
            air, nh, do = (after - before).mean(axis=0)
            gain = -100*air / before[:,0].mean()
            passed = (gain >= .5 if label=="original" else air <= -1) and nh <= 0 and do <= 0
            scores.append(dict(period=period,seed=seed,model=model,reference=label,
                               air=air,nh=nh,do=do,saving_pct=gain,passed=passed))
    score = pd.DataFrame(scores)
    pd.DataFrame(facts).to_csv(out/"operation.csv",index=False)
    score.to_csv(out/"metrics.csv",index=False)
    v = score.groupby(["seed","reference"]).passed.all().unstack()
    v["joint"] = v.original & v.up
    v.to_csv(out/"verdict.csv")
    print(v.to_string())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    report(a.root,a.out)
