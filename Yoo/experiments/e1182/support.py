"""Observed support for adjacent total-aeration regimens in comparable process states."""
import csv
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.environ.get("E1182_OUT", ROOT/"e1182"))
TABLES = Path(os.environ.get("E1182_TABLES", HERE))
SOURCE = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv")
spec = importlib.util.spec_from_file_location("calendar_stats", HERE.parent/"e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
TIMES = np.arange(12, 73, 12)
HORIZONS = (1, 4, 12)
BANDS = ((.86,.94), (.96,1.04))


def read():
    splits = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    excluded = set(splits["val"] + splits["test"])
    excluded.update(d for i,d in enumerate(splits["train"]) if i//7 in (3,7,11,15,19,23))
    with np.load(ROOT/"e1176/actions.npz") as metadata:
        parts = np.split(metadata["day"], [81,108])
    days = [[d for d in p if d not in excluded] for p in parts]
    assert list(map(len,days)) == [63,21,20]
    all_days = np.concatenate(days)
    assert (all_days[1:] > all_days[:-1]).all()
    records = {d: [] for d in all_days}
    with SOURCE.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            day, clock = row["DATETIME"].split()
            if day not in records:
                continue
            assert pd.Timedelta(clock).total_seconds() == 60*(12+15*len(records[day]))
            vals = [float(row[k]) for k in ("NH4","NO3","DO_1","DO_2","DO_3","Q_inf","Temp")]
            records[day].append([*vals,sum(float(row[f"Q_air_{i}"]) for i in range(1,6))])
            if day == all_days[-1] and len(records[day]) == 96:
                break
    raw = np.array([records[day] for day in all_days])
    assert raw.shape == (104,96,8) and np.isfinite(raw).all()
    return all_days,raw


def main():
    days,raw = read()
    state = raw[:,TIMES].copy()
    state[...,-1] = raw[:,TIMES-1,-1]
    sd = state[:63].reshape(-1,8).std(0)
    assert (sd>0).all()
    order = np.stack([np.argsort(cdist(state[63:,j]/sd,state[:63,j]/sd),kind="stable")
                      for j in range(6)],axis=1)
    prev = raw[:63,TIMES-1,-1]
    assert (prev>0).all()
    ratio = raw[:63,TIMES[:,None]+np.arange(12),-1]/prev[...,None]
    tables = []
    counts = np.zeros((3,2,41,6,2),dtype=int)
    for h_index,h in enumerate(HORIZONS):
        for b,(lo,hi) in enumerate(BANDS):
            match = ((ratio[...,:h] >= lo) & (ratio[...,:h] <= hi)).all(-1)
            hits = match[order,np.arange(6)[None,:,None]]
            for k_index,k in enumerate((10,63)):
                counts[h_index,k_index,:,:,b] = hits[...,:k].sum(-1)
    assert (np.diff(counts,axis=0)<=0).all() and (counts[:,0]<=counts[:,1]).all()
    for label,sl in (("early",slice(0,21)),("late",slice(21,None))):
        w = stats.weights(days[63:][sl])
        for i,h in enumerate(HORIZONS):
            for j,k in enumerate((10,63)):
                pair = counts[i,j,sl]
                for m in (1,2):
                    both = (pair>=m).all(-1)
                    draws = w @ both.mean(1)
                    tables.append([label,h,k,m,both.size,int(both.sum()),int((pair[...,0]>=m).sum()),
                                   int((pair[...,1]>=m).sum()),*np.r_[draws[0],np.percentile(draws[1:],[2.5,97.5])]])
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"support.npz",days=days,times=TIMES,order=order,counts=counts,ratio=ratio,sd=sd)
    df = pd.DataFrame(tables,columns=["period","steps","neighbors","minimum","windows","both","cut","hold","rate","lo","hi"])
    df.to_csv(TABLES/"support.csv",index=False)
    print(df.query("minimum==2").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
