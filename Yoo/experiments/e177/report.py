"""Aggregate the 40 days and five simulator members before testing the eight paired seeds."""
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("/home/jio/fcsrl_src/results")
OUT = ROOT / "e177/main"
SIGNS = np.array(list(product((-1, 1), repeat=8)))
METHODS = ("native", "total", "rank", "reverse", "flat")


def two_sided_p(vector):
    assert len(vector) == 8
    return float((np.abs(SIGNS @ vector) >= abs(vector.sum()) - 1e-9).mean())


def metrics(path):
    with np.load(path) as raw:
        nh4, do, air = raw["nh4"], raw["do"], raw["air"]
        assert nh4.shape == do.shape == air.shape == (200,95)
        assert np.isfinite([nh4, do, air]).all()
        flags_n, flags_d = nh4 > 4, do > 2
        np.testing.assert_array_equal(raw["v_nh4"],flags_n)
        np.testing.assert_array_equal(raw["v_do"],flags_d)
        n, d = flags_n.sum(1), flags_d.sum(1)
        tie_fraction = (~np.diff(np.sort(air),axis=1).astype(bool)).sum(1)/95
        return pd.DataFrame(dict(date=raw["day"],member=raw["member"],air=air.sum(1)*.25,
                                 cost=n+d,nh4_min=15*n,do_min=15*d,
                                 excess=(nh4-4).clip(min=0).sum(1)*.25,tie_extra_fraction=tie_fraction))


def main():
    records = []
    for world in ("v11","past148"):
        for seed in range(8):
            folder = OUT / world / f"seed_{seed}"
            for method in METHODS:
                for arm in (("flat",) if method == "flat" else ("full","frozen")):
                    path = (ROOT/f"e174/main/{arm}/seed_{seed}/{world}_off.npz" if method == "native"
                            else folder/("flat.npz" if method == "flat" else f"{method}_{arm}.npz"))
                    records.append(metrics(path).assign(seed=seed,world=world,method=method,arm=arm))
    data = pd.concat(records,ignore_index=True)
    data.to_csv(OUT/"episodes.csv",index=False)
    cols = ["air","cost","nh4_min","do_min","excess","tie_extra_fraction"]
    groups = ["world","method","arm","seed"]
    ops = data.groupby(groups)[cols].mean()
    ops.to_csv(OUT/"operating_points.csv")
    ops.groupby(groups[:-1]).mean().to_csv(OUT/"summary.csv")
    pairs, tests = [], []
    for world in ("v11","past148"):
        for method in METHODS[:-1]:
            delta = ops.loc[(world,method,"full")] - ops.loc[(world,method,"frozen")]
            assert len(delta) == 8
            if method != "native":
                np.testing.assert_allclose(delta.air,0,atol=1e-6,rtol=0)
            pairs.append(delta.assign(world=world,method=method).reset_index())
            counts = np.rint(delta.cost.to_numpy()*200).astype(int)
            np.testing.assert_allclose(counts,200*delta.cost,atol=1e-8,rtol=0)
            ranks = np.zeros(8)
            valid = counts != 0
            ranks[valid]=rankdata(abs(counts[valid]))*np.sign(counts[valid])
            tests.append(dict(world=world,method=method,**delta[cols[:-1]].mean().to_dict(),
                              favorable_seeds=int((counts<0).sum()), p_mean=two_sided_p(counts),
                              p_signed_rank=two_sided_p(ranks),sd_cost=delta.cost.std()))
    test = pd.DataFrame(tests)
    test.to_csv(OUT/"tests.csv",index=False)
    pd.concat(pairs).to_csv(OUT/"paired.csv",index=False)
    primary = test[test.method=="rank"]
    reverse = test[test.method=="reverse"]
    passed = bool(((primary.cost < 0) & (primary.p_mean<=.05)).all() and (reverse.cost<0).all())
    outcome = dict(timing_advantage=passed,
                   nh4_advantage=bool(passed and ((primary.nh4_min<=0)&(primary.excess<=0)).all()))
    (OUT/"decision.json").write_text(json.dumps(outcome,indent=2)+"\n")
    print(test.round(3).to_string(index=False),outcome,sep="\n")


if __name__ == "__main__":
    main()
