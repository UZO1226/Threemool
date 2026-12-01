"""Compare each difference to its own follow-up rule's unperturbed trajectory."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def report(root, out):
    frames = []
    for p in (108,148):
        for s in range(10,15):
            f = pd.read_csv(root/f"p{p}_s{s}/events.csv.gz",float_precision="round_trip")
            assert not f.duplicated(["rule","size","episode"]).any()
            frames.append(f.assign(prefix=p,seed=s))
    all_events = pd.concat(frames, ignore_index=True)
    rows, gates = [], []
    for (p,s), group in all_events.groupby(["prefix","seed"]):
        spread = group.groupby(["rule","size"]).air.std()
        gate = dict(prefix=p, seed=s)
        for (rule,size), f in group.groupby(["rule","size"]):
            denom = spread[rule,"original"]
            ratio = spread[rule,size]/denom if denom>0 else np.nan
            rows.append(dict(prefix=p,seed=s,rule=rule,size=size,n=len(f),air_sd=spread[rule,size],
                             original_sd=denom,ratio=ratio,air_mean=f.air.mean(),nh_mean=f.nh.mean(),
                             do_mean=f["do"].mean(),above100=(f.air.abs()>100).sum()))
            if size=="ten" and rule!="hard":
                gate[rule] = bool(ratio<.30 and spread[rule,size]<spread["hard",size]) if denom>0 else None
        gate["both"] = gate["weighted"] and gate["actor"]
        gates.append(gate)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"sensitivity.csv",index=False)
    decisions = pd.DataFrame(gates)
    decisions.to_csv(out/"decisions.csv",index=False)
    print(decisions.to_string(index=False))
    print(summary.query("size=='ten'").groupby(["prefix","rule"])[["ratio","air_sd","original_sd","air_mean","nh_mean","do_mean"]].mean().round(3))
    print(summary.query("size=='ten'").groupby(["prefix","rule"]).above100.sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    report(a.root,a.out)
