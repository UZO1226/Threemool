"""Paired seed and date estimates on counterfactual returns from seven held-out fits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from window import ARMS, OUT, PERIODS, SOURCE, STEPS, archived

HERE = Path(__file__).resolve().parent
WINDOWS = (0, 3, 6)
TARGETS = ("3h", "6h", "day")


def read(cond):
    pred = []
    for seed in range(32):
        models = []
        for h in WINDOWS:
            for arm in ARMS:
                if h:
                    with np.load(OUT/f"seed{seed}/{arm}_{h}.npz") as z:
                        assert z["steps"] == STEPS
                        pair = z[cond]
                else:
                    pair = archived(seed, arm, cond)
                models.append(pair[:, 1:6, 0] - pair[:, 1:6, 1])
        pred.append(models)
    with np.load(SOURCE/f"{cond}.npz") as z:
        dates, nh = z["day"], z["state"][:, 1:6, 0]
    traces = []
    for fit in (198, 1, 2, 3, 4, 5, 6):
        with np.load(SOURCE.parent/f"e1113/{cond}_{fit}.npz") as z:
            np.testing.assert_array_equal(z["day"], dates)
            traces.append(z["trace"])
    diff = np.mean(traces, axis=0)
    truth = np.stack([np.column_stack([diff[:, j, 12*j:12*j+k].mean(-1)
                                       for j in range(1, 6)]) for k in (12, 24)]
                     + [diff[:, 1:6].mean(-1)], axis=-1)
    return np.asarray(pred).transpose(2,3,0,1), truth, nh, dates


def estimates(pred, truth, nh, ids):
    by_stage = []
    for j in range(5):
        values = np.column_stack((pred[ids, j].reshape(len(ids), -1), truth[ids, j], nh[ids, j]))
        ranks = rankdata(values, axis=0)
        ranks -= ranks.mean(0)
        ctrl = ranks[:, -1:]
        residual = ranks[:, :-1] - ctrl * ((ctrl.T @ ranks[:, :-1]) / (ctrl.T @ ctrl))
        norms = np.linalg.norm(residual, axis=0)
        if np.any(norms < 1e-10):
            raise ValueError("Undefined stage partial rank correlation")
        residual /= norms
        by_stage.append((residual[:, :-3].T @ residual[:, -3:]).reshape(32, 3, 2, 3))
    return np.mean(by_stage, axis=0)


def contrasts(v):
    values = {}
    for j,h in enumerate(WINDOWS):
        for k, arm in enumerate(("H","F")):
            values[f"{arm}_{h}"] = v[:, j, k]
        values[f"F_minus_H_{h}"] = v[:, j, 1] - v[:, j, 0]
    for h in (3,6):
        for key in ("H","F","F_minus_H"):
            values[f"{key}_{h}_vs_day"] = values[f"{key}_{h}"] - values[f"{key}_0"]
    values["F_3_vs_6"] = values["F_3"] - values["F_6"]
    return values


def calendar_draws(dates):
    offset = (dates.astype("datetime64[D]") - np.datetime64(dates[0])).astype(int)
    length = int(offset[-1]+1)
    cells = np.full(length, -1)
    cells[offset] = np.arange(len(dates))
    starts = np.random.default_rng(1120).integers(length,size=(399,(length+3)//4,1))
    for sample in ((starts + np.arange(4)) % length).reshape(399,-1)[:, :length]:
        ix = cells[sample]
        yield (5*ix[ix>=0,None] + np.arange(5)).ravel()


def main():
    seed_draw = np.random.default_rng(1120).integers(32,size=(10000,32))
    rows, seed_rows = [], []
    for cond in PERIODS:
        p,t,n,dates = read(cond)
        point = contrasts(estimates(p,t,n,np.arange(len(n))))
        boot = {key: [] for key in point}
        for ids in calendar_draws(dates):
            for key, x in contrasts(estimates(p,t,n,ids)).items():
                boot[key].append(x.mean(0))
        for key,x in point.items():
            sd = np.quantile(x[seed_draw].mean(1), [.025,.975], axis=0)
            dd = np.quantile(boot[key], [.025,.975], axis=0)
            for i,target in enumerate(TARGETS):
                rows.append((cond,target,key,x[:,i].mean(),*sd[:,i],*dd[:,i]))
                seed_rows.extend((cond,target,key,s,val) for s,val in enumerate(x[:,i]))
    frame = pd.DataFrame(rows,columns=["condition","target","method","point","seed_lo","seed_hi","day_lo","day_hi"])
    frame.to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(seed_rows,columns=["condition","target","method","seed","partial"]).to_csv(HERE/"seeds.csv",index=False)
    primary = frame[frame.target!="day"].set_index(["method","condition","target"])
    f = primary.loc["F_6_vs_day"]
    extra = primary.loc["F_minus_H_6_vs_day"]
    passing = (f.seed_lo>0) & (f.day_lo>0) & (extra.seed_lo>0) & (extra.day_lo>0)
    with np.load(OUT/"labels.npz") as z:
        outside = max(z["outside3"].item(), z["outside6"].item())
    verdict = dict(outside_max=outside, seed_gain_cells=int((f.seed_lo>0).sum()),
                   date_and_seed_gain_cells=int(((f.day_lo>0)&(f.seed_lo>0)).sum()),
                   representation_cells=int(passing.sum()), seed_support=bool(outside<=.01 and (f.seed_lo>0).sum()>=3),
                   closed_loop_candidate=bool(outside<=.01 and passing.sum()>=3))
    (HERE/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(verdict,flush=True)


if __name__ == "__main__":
    main()
