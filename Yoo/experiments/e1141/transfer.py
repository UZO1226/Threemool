"""Evaluate a daily policy lottery whose probabilities are calibrated only once."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1140"))
import members as prev

RAW = Path(os.environ.get("E1141_OUT", prev.ROOT / "e1141"))
TABLES = Path(os.environ.get("E1141_TABLES", HERE))
ARMS = np.concatenate((prev.LABELS, ["U"]*len(prev.replay.DEPTH)))
SETTINGS = np.concatenate((prev.SETTINGS, prev.replay.DEPTH))
BUDGETS = (1., 1.5)
NAMES = ("F", "H", "N", "U")


def calibrate():
    days, panel = prev.read("train", 0)
    env, floor, digest, fb, _ = prev.replay.prev.old.start(0, days, range(5), 1)
    paths = prev.replay.uniform(env, fb, floor, days)
    values = prev.REF.metrics(paths).reshape(len(prev.replay.DEPTH),len(days),5,4)
    RAW.mkdir(exist_ok=True,parents=True)
    temp = RAW / "uniform.part.npz"
    np.savez_compressed(temp, day=days, digest=digest, depth=prev.replay.DEPTH, trace=paths)
    temp.replace(RAW / "uniform.npz")
    air = np.concatenate((panel, values))[:,:,:4,0].mean((1,2))
    saving = 100 * (1 - air/air[0])
    locks = []
    for budget in BUDGETS:
        for arm in NAMES:
            ids = np.flatnonzero((ARMS=="B") | (ARMS==arm))
            hits = np.flatnonzero(saving[ids]>=budget)
            if not hits.size:
                locks.append([budget,arm,False,0,0,0.])
                continue
            k = hits[0]
            lo, hi = ids[k-1], ids[k]
            prob = (budget-saving[lo])/(saving[hi]-saving[lo])
            assert 0 <= prob <= 1
            np.testing.assert_allclose((1-prob)*saving[lo]+prob*saving[hi], budget)
            locks.append([budget,arm,True,SETTINGS[lo],SETTINGS[hi],prob])
    df = pd.DataFrame(locks,columns=["budget","arm","available","low","high","prob_high"])
    data = df.to_csv(index=False)
    lock = TABLES / "mixtures.csv"
    TABLES.mkdir(exist_ok=True,parents=True)
    if lock.exists():
        assert data == lock.read_text()
    else:
        lock.write_text(data)
    print(data,flush=True)


def panel_for(period, fit):
    days, policies = prev.read(period, fit)
    path = (prev.ROOT / f"e1125/{period}_0.npz" if fit==0
            else prev.ROOT / f"e1139/{period}_{fit}.npz")
    with np.load(path) as z:
        np.testing.assert_array_equal(z["day"], days)
        keep = z["arm"]=="U"
        if fit==0:
            keep &= z["last"]
        np.testing.assert_array_equal(z["depth" if fit==0 else "setting"][keep],prev.replay.DEPTH)
        uniform = prev.REF.metrics(z["trace"][keep]).reshape(7,len(days),5,4)
        np.testing.assert_array_equal(prev.REF.metrics(z["trace"][:1]).reshape(1,len(days),5,4),policies[:1])
    return days, np.concatenate((policies,uniform)).mean(2)


def index(arm, setting):
    return np.flatnonzero((ARMS==("B" if setting==0 else arm)) & (SETTINGS==setting)).item()


def evaluate():
    locks = pd.read_csv(TABLES/"mixtures.csv",float_precision="round_trip")
    metrics = prev.stats.METRICS
    summaries, contrasts, decisions = [], [], []
    for period in ("held","dev_raw"):
        days, source = panel_for(period, 0)
        others = []
        for fit in prev.replay.prev.SEEDS:
            day, panel = panel_for(period, fit)
            np.testing.assert_array_equal(day, days)
            others.append(panel)
        weights = prev.stats.weights(days)
        for model, panel in (("original",source),("refits",np.mean(others,axis=0))):
            neutral = weights @ panel[0]
            for budget in BUDGETS:
                results = {}
                for row in locks[locks.budget==budget].itertuples():
                    if not row.available:
                        results[row.arm] = np.full_like(neutral,np.nan)
                        continue
                    low, high = index(row.arm,row.low),index(row.arm,row.high)
                    mixed = (1-row.prob_high)*panel[low]+row.prob_high*panel[high]
                    change = weights @ mixed - neutral
                    change[:,0] *= -100/neutral[:,0]
                    results[row.arm] = change
                    for j, metric in enumerate(metrics):
                        summaries.append([period,model,budget,row.arm,metric,*prev.stats.summary(change[:,j])])
                wins = {}
                for name, ref in (("F","N"),("F","H"),("N","U")):
                    diff = results[ref]-results[name]
                    diff[:,0] *= -1
                    for j, metric in enumerate(metrics):
                        contrasts.append([period,model,budget,name,ref,metric,*prev.stats.summary(diff[:,j])])
                    nh = prev.stats.summary(diff[:,1])
                    wins[name,ref] = bool(np.all(diff[0,[0,2,3]]>=0) and nh[1]>0 and nh[3]==399)
                for arm, refs in (("F",("H","N")),("N",("U",))):
                    point = results[arm][0]
                    operating = bool(point[0]>=budget and np.all(point[1:]<=prev.stats.LIMIT))
                    decisions.append(dict(period=period,model=model,budget=budget,arm=arm,
                        operating=operating,passes=operating and all(wins[arm,ref] for ref in refs)))
    for name,data,extra in (("operating",summaries,["arm"]),("contrasts",contrasts,["arm","reference"])):
        pd.DataFrame(data,columns=["period","model","budget",*extra,"metric","point","lo","hi","valid"]).to_csv(TABLES/f"{name}.csv",index=False)
    primary = [r["passes"] for r in decisions if (r["model"],r["budget"],r["arm"])==("refits",1.,"F")]
    assert len(primary)==2
    (TABLES/"verdict.json").write_text(json.dumps(dict(primary=all(primary),cells=decisions),indent=2)+"\n")
    print("primary period results",primary)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("calibrate","evaluate"))
    args = parser.parse_args()
    if args.phase=="calibrate":
        calibrate()
    else:
        evaluate()
