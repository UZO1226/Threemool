"""Re-score recorded decision windows under three inflow information sets."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
RAW = Path(os.getenv("E1183_OUT", ROOT/"e1183"))
TABLES = Path(os.getenv("E1183_TABLES", HERE))
DATA = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")
ARMS = ("feasibility", "head", "nh4")
SOURCES = ("interpolated", "last", "lag60")
PERIODS = (("early", slice(0,21)), ("late", slice(21,None)))
spec = importlib.util.spec_from_file_location("date_blocks", HERE.parent/"e1121/report.py")
blocks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blocks)


def inputs():
    with np.load(ROOT/"e1182/support.npz") as z:
        days, steps = z["days"][63:], z["times"]
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    excluded = set(split["val"] + split["test"])
    excluded.update(d for i,d in enumerate(split["train"]) if i//7 in (3,7,11,15,19,23))
    assert len(days)==41 and set(days).isdisjoint(excluded)
    np.testing.assert_array_equal(steps, np.arange(12,73,12))
    with np.load(ROOT/"e1150/inputs.npz") as z:
        idx = np.flatnonzero(np.isin(z["day"],days))
        np.testing.assert_array_equal(z["day"][idx], days)
        states = z["states"][idx]
        previous = z["priorities"][:,:,idx].transpose(0,2,1)
    return days, steps, states, previous


def source_values(days, steps):
    with (DATA/"train_val_test_online_dataset.csv").open() as f:
        origin = pd.Timestamp(next(csv.DictReader(f,delimiter="\t"))["DATETIME"])
    offsets = (days.astype("datetime64[D]") - np.datetime64(origin.date())).astype(int)
    origin_min = origin.hour*60 + origin.minute
    query = (1440*offsets[:,None] + 12 + 15*steps - origin_min)/1440
    allowed = set(offsets)
    clock, values = [], []
    with (DATA/"train_val_test_dynamic_influent.csv").open() as f:
        reader = csv.DictReader(f,delimiter="\t")
        next(reader)
        for row in reader:
            stamp = float(row["Time"])
            if stamp > query.max()+1/24:
                break
            if int(stamp + origin_min/1440) in allowed:
                clock.append(stamp)
                values.append(float(row["S_NH"]))
    clock, values = np.array(clock), np.array(values)
    assert (np.diff(clock)>0).all()
    left = np.searchsorted(clock,query,side="right")-1
    delayed = np.searchsorted(clock,query-1/24,side="right")-1
    right = np.where(clock[left]==query,left,left+1)
    assert delayed.min()>=0 and right.max()<len(clock)
    for idx in (delayed,left,right):
        assert np.all(np.floor(clock[idx]+origin_min/1440)==offsets[:,None])
    stamp = np.stack([clock[right],clock[left],clock[delayed]])
    value = np.stack([np.interp(query,clock,values),values[left],values[delayed]])
    return query, stamp, value


def summarize(days, pos, scores, values, query, stamp):
    rows = []
    for period,sl in PERIODS:
        w = blocks.weights(days[sl])
        for a,arm in enumerate(ARMS):
            original = pos[a,0,sl]
            for s in (1,2):
                new = pos[a,s,sl]
                flipped = original!=new
                draws = w @ flipped.mean(1)
                lo,hi = np.quantile(draws[1:],[.025,.975])
                rows.append(dict(period=period,arm=arm,source=SOURCES[s],windows=new.size,
                    native_cut=int(original.sum()), lost_cut=int((original & ~new).sum()),
                    gained_cut=int((~original & new).sum()), flips=int(flipped.sum()),
                    fraction=draws[0],lo=lo,hi=hi,
                    mean_abs_score=np.abs(scores[a,s,sl]-scores[a,0,sl]).mean(),
                    mean_abs_mg_l=np.abs(values[s,sl]-values[0,sl]).mean(),
                    mean_lead_min=((stamp[0,sl]-query[sl])*1440).mean(),
                    mean_age_min=((query[sl]-stamp[s,sl])*1440).mean()))
    return pd.DataFrame(rows)


def main():
    sys.path.insert(0,str(HERE.parent/"e1116"))
    import feedback as fb
    days,steps,states,previous = inputs()
    query,stamp,values = source_values(days,steps)
    np.testing.assert_allclose(states[:,:,9],values[0]/50,rtol=0,atol=1e-6)
    models = fb.bank()
    with np.load(ROOT/"e1116/calibration.npz") as z:
        ref = {key:z[key] for key in ARMS}
    with np.load(ROOT/"e1121/cutoffs.npz") as z:
        thresholds = np.stack([z[k][0] for k in ARMS])
    scores = np.empty((3,3,len(days),len(steps)))
    for s in range(3):
        x = states.copy()
        if s:
            x[:,:,9] = values[s]/50
        for a,arm in enumerate(ARMS):
            sig = None if arm=="nh4" else fb.signals(models[arm],x).reshape(len(days),6,32)
            for j in range(6):
                scores[a,s,:,j] = fb.decision_score(arm,x[:,j],None if sig is None else sig[:,j],ref,j)
    pos = scores <= thresholds[:,None,None,:]
    np.testing.assert_allclose(scores[:2,0],previous,rtol=0,atol=1e-5)
    np.testing.assert_array_equal(pos[:2,0],previous<=thresholds[:2,None,:])
    np.testing.assert_array_equal(scores[2,1:],np.broadcast_to(scores[2,0],scores[2,1:].shape))
    RAW.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(RAW/"decisions.npz",days=days,steps=steps,query=query,stamps=stamp,
                        values=values,scores=scores,cut=pos,thresholds=thresholds,arms=ARMS,sources=SOURCES)
    table = summarize(days,pos,scores,values,query,stamp)
    table.to_csv(TABLES/"summary.csv",index=False)
    print(table.to_string(index=False))


if __name__=="__main__":
    main()
