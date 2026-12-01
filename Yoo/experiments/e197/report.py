"""Summarize sensitivity against the matching model's zero-cut trajectory."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def report(root,out):
    frames, accuracy = [], []
    for p in (108,148):
        f = pd.read_csv(root/f"mae_{p}.csv")
        for column in ["nh","do1","do2","do3"]:
            error = f.groupby("model")[column].mean()
            ratio = error.interpolated/error.raw
            accuracy.append(dict(prefix=p,signal=column,raw=error.raw,interpolated=error.interpolated,
                                 ratio=ratio,within=abs(ratio-1)<=.05))
        for s in range(10,15):
            g=pd.read_csv(root/f"p{p}_s{s}/events.csv.gz",float_precision="round_trip")
            assert not g.duplicated(["episode","size","model"]).any()
            frames.append(g.assign(prefix=p,seed=s))
    accuracy=pd.DataFrame(accuracy)
    accuracy.to_csv(out/"accuracy.csv",index=False)
    paired=pd.concat(frames,ignore_index=True).pivot(index=["prefix","seed","day","episode","member","t","size"],
                 columns="model",values=["air","nh","do","raw_changed_trees"]).reset_index()
    rows=[]
    for (p,s,size),group in paired.groupby(["prefix","seed","size"]):
        raw, sm = group["air"]["raw"],group["air"]["interpolated"]
        ratio=sm.std()/raw.std() if raw.std()>0 else np.nan
        big=raw.abs()>100
        change=group["raw_changed_trees"]["raw"]>0
        rows.append(dict(prefix=p,seed=s,size=size,n=len(raw),raw_sd=raw.std(),interp_sd=sm.std(),ratio=ratio,
                         raw_mean=raw.mean(),interp_mean=sm.mean(),raw_nh=group["nh"]["raw"].mean(),
                         interp_nh=group["nh"]["interpolated"].mean(),raw_do=group["do"]["raw"].mean(),
                         interp_do=group["do"]["interpolated"].mean(),raw_big=big.sum(),interp_big=(sm.abs()>100).sum(),
                         cross_big=(change&big).sum(),cross_small=(change&~big).sum(),
                         same_sign=(np.sign(sm)==np.sign(raw)).sum()))
    summary=pd.DataFrame(rows)
    summary.to_csv(out/"sensitivity.csv",index=False)
    print(accuracy.to_string(index=False))
    ten=summary[summary["size"]=="ten"]
    print(ten[["prefix","seed","raw_sd","interp_sd","ratio"]].round(3).to_string(index=False))
    print(ten.groupby("prefix")[["n","raw_big","interp_big","cross_big","cross_small","same_sign"]].sum())
    print(ten.groupby("prefix")[["raw_sd","interp_sd","ratio","raw_mean","interp_mean","raw_nh","interp_nh","raw_do","interp_do"]].mean().round(3))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    report(args.root,args.out)
