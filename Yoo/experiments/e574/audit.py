"""Replay archived thresholds and estimate same-date randomized program assignment."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NAMES = ("nh", "max_do", "change_nh", "change_do", "volume", "guard_delta")


def measure(trace, end):
    a, h, o = np.moveaxis(trace[..., :end, :], -1, 0)
    return np.stack((.25*a.sum(-1),15*(h>4).sum(-1),15*(o>2).sum(-1),h.mean(-1)), axis=-1)


def run(root):
    rules = pd.read_csv(HERE/"decisions.csv", float_precision="round_trip")
    observed = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    results = []
    for (seed, stage, world), frame in rules.groupby(["seed","stage","world"]):
        folder = f"s{seed}"
        key = f"{stage}_{world}.npz"
        with np.load(root/"e570_accept_decline"/folder/key) as f:
            menus, day, member = f["routes"], f["day"], f["member"]
        with np.load(root/"e416_four_flow_choices"/folder/key) as f:
            paths, code = f["paths"], f["code"]
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            neutral = np.stack([f[k] for k in ("air","nh4","max_do")], axis=-1)
        rows = np.arange(len(day))
        lookup = {(d, m): r for r, (d, m) in enumerate(zip(day, member))}
        program_ids = {"keep": np.zeros(len(day), int)}
        active = {}
        for name, log in frame.groupby("method"):
            assigned = np.zeros(len(day), int)
            selected_rows = []
            for v in log.itertuples():
                r = lookup[v.day, v.member]
                t = 15+6*((code[r]-1)//3)
                y = paths[menus[0, r], r]
                now = y[t-1, 1:].astype(np.float32).astype(float)
                before = y[t-4, 1:].astype(np.float32).astype(float)
                x = np.array([getattr(v, f) for f in NAMES])
                np.testing.assert_allclose(x[:5], np.r_[now,now-before,.25*y[t-3:t,0].sum()], rtol=0, atol=1e-8)
                if v.days:
                    assert np.datetime64(v.latest)+1 < np.datetime64(v.day)
                pred = v.low if v.field < 0 or x[v.field] <= v.threshold else v.high
                assert pred == v.program
                assigned[r] = pred
                selected_rows.append(r)
            assert len(set(selected_rows)) == len(log)
            program_ids[name] = assigned
            active[name] = np.array(selected_rows)
        for end in (95, 120):
            off, costs = measure(neutral,end), measure(paths,end)
            for name, labels in program_ids.items():
                delta = (costs[menus[labels,rows],rows]-off).mean(0)
                v = observed.loc[(seed,stage,world,name,end)]
                pct = -100*delta[0]/off[:,0].mean()
                np.testing.assert_allclose(np.r_[pct,delta], v[["saving","air","nh","do","mean_nh"]].to_numpy(float), rtol=0, atol=1e-8)
                ok = (delta[1:] <= np.array([0,0,.05])+1e-9).all()
                assert ok == v.water and (ok and pct >= .5-1e-9) == v.half
            actual = program_ids["joint"]
            chosen = costs[menus[actual,rows],rows].copy()
            for d in np.unique(day):
                r = active["joint"][day[active["joint"]] == d]
                if len(r):
                    chosen[r] = [costs[menus[actual[r],i],i].mean(0) for i in r]
            delta = (chosen-off).mean(0)
            saving = -100*delta[0]/off[:,0].mean()
            safe = (delta[1:] <= np.array([0,0,.05])+1e-9).all()
            results.append(dict(seed=seed,stage=stage,world=world,end=end,saving=saving,water=safe,
                                half=safe and saving>=.5-1e-9,**dict(zip(("air","nh","do","mean_nh"),delta))))
    assert len(results) == 40 and len(observed) == 200
    pd.DataFrame(results).to_csv(HERE/"shuffle.csv",index=False)
    print(len(rules), "decisions and", len(observed), "endpoints audited")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
