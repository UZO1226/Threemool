"""Reconstruct recorded low and high airflow episodes from their measured initial states."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e30"))
from darrow_env import Dynamics, load_days

BINS = [2., 3., 3.5, 4., 5.]


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(s, e) for s, e in edges.reshape(-1, 2) if s > 0 and e < len(mask) and e-s >= 4]


def catalogue(days, periods):
    fit = [days[d] for d in periods["fit108"]]
    band = np.searchsorted(BINS, np.concatenate([g["state"][:, 0] for g in fit]))
    flows = np.concatenate([g["air"] for g in fit])
    table = {q: np.array([np.quantile(flows[band == i], q) for i in range(6)]) for q in (.10, .25, .50)}
    records = []
    for period, dates in periods.items():
        for day in dates:
            air = days[day]["air"][:-1]
            nh = days[day]["state"][:-1, 0]
            band = np.searchsorted(BINS, nh)
            for kind, q in (("low25",.25), ("high50",.5), ("low10",.1), ("low50",.5)):
                mask = air > table[q][band] if kind == "high50" else air <= table[q][band]
                for start, end in spans(mask):
                    records.append((period, kind, day, start, end, end-start, nh[start]))
    cols = ["period","kind","day","start","end","length","initial"]
    return pd.DataFrame(records, columns=cols), pd.DataFrame(table)


def simulate(catalog, days, dynamics):
    # Episodes from different thresholds can share the exact same measured starting state.
    longest = catalog.groupby(["day","start"]).length.max()
    dates, starts = zip(*longest.index)
    starts = np.array(starts)
    runs = np.asarray(longest)
    nh_pred = np.full((len(runs), runs.max()+1, 5), np.nan)
    day_list = [days[d] for d in dates]
    state = np.repeat(np.stack([d["state"][t] for d,t in zip(day_list,starts)])[:,None,:], 5, axis=1)
    for step in range(runs.max()):
        ids = np.flatnonzero(runs > step)
        time = starts[ids]+step
        def inputs(key, offset=0):
            return np.repeat(np.stack([day_list[j][key][t+offset] for j,t in zip(ids,time)]),5,axis=0)
        out = dynamics.step(state[ids].reshape(-1,5), inputs("exo"), inputs("zone"),
                            inputs("zone",-1), np.tile(np.arange(5),len(ids)))
        state[ids] = out.reshape(-1,5,5)
        nh_pred[ids,step+1] = state[ids,:,0]
    result = catalog.copy()
    keys = longest.index.get_indexer(pd.MultiIndex.from_frame(result[["day","start"]]))
    assert (keys >= 0).all()
    pred = nh_pred[keys, result.length.to_numpy()]
    for i in range(5):
        result[f"member{i}"] = pred[:,i]
    result["measured"] = [days[d]["state"][t,0] for d,t in zip(result.day,result.end)]
    result["predicted"] = pred.mean(1)
    result["error"] = result.measured - result.predicted
    result["error4"] = [days[d]["state"][t+4,0] for d,t in zip(result.day,result.start)] - nh_pred[keys,4].mean(1)
    return result


def run(root):
    dst = root / "e220"
    dst.mkdir(exist_ok=True)
    prepared = root / "e139/main"
    split, days = load_days(prepared / "prefix148/prepared/data.pkl")
    early, _ = load_days(prepared / "prefix108/prepared/data.pkl")
    periods = dict(fit108=early["train"], early40=early["val"], late40=split["val"])
    assert periods["fit108"]+periods["early40"] == split["train"]
    assert list(map(len,periods.values())) == [108,40,40]
    catalog, table = catalogue(days,periods)
    table.to_csv(dst/"quantiles.csv",index=False)
    pd.DataFrame([(p,d) for p,ds in periods.items() for d in ds],columns=["period","day"]).to_csv(dst/"dates.csv",index=False)
    for world, prep in (("raw",prepared/"prefix108/prepared"), ("refit",root/"e198/prefix108")):
        result = simulate(catalog, days, Dynamics(prep/"surrogate.pkl"))
        assert np.isfinite(result.select_dtypes("number")).all().all()
        result.to_csv(dst/f"episodes_{world}.csv",index=False)
        print(world,len(result),"segments",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
