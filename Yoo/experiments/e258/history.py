"""Apply one second-stage scale choice after a common closed-loop history."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e256"))
from morning import FEATURES, morning

MID=("nh4_now","do_now","nh4_change","do_change","air_mean","modified")
COLS=["air","nh","do"]
ID=["day","member"]


def dataset(root):
    branches=pd.read_csv(root/"e257_delayed/episodes.csv")
    frames=[]
    for (p,s,m),g in branches.groupby(["prefix","seed","model"]):
        base=g[g.arm.eq("baseline")].set_index(ID,verify_integrity=True)
        alt=g[g.arm.eq("delayed")].set_index(ID,verify_integrity=True).loc[base.index]
        d=base.reset_index().drop(columns="arm")
        d[["d_"+x for x in COLS]]=(alt[COLS]-base[COLS]).to_numpy()
        with np.load(root/"e201"/m/f"p{p}_s{s}"/"shield_actor_1000.npz") as z:
            assert list(zip(z["day"],z["member"]))==list(base.index)
            nh,do,air,prop=[z[k][:,:16] for k in ("nh4","max_do","air","proposed_air")]
        for col,values in zip(MID,(nh[:,-1],do[:,-1],nh[:,-1]-nh[:,-5],do[:,-1]-do[:,-5],
                                   air.mean(axis=1),(abs(air-prop)>1).mean(axis=1))):
            d[col]=values
        frames.append(d)
    df=pd.concat(frames,ignore_index=True)
    obs=pd.concat([morning(root,p) for p in (108,148)])
    assert obs.index.is_unique
    return df.join(obs,on="day",validate="many_to_one")


def choices(f,rule):
    field,cut,side=rule
    if field=="fixed":
        return np.full(len(f),side=="all")
    return (f[field]<=cut).to_numpy() if side=="le" else (f[field]>cut).to_numpy()


def effect(f,chosen):
    diff=f[["d_"+k for k in COLS]].to_numpy()
    change=(diff*chosen[:,None]).mean(axis=0)
    return dict(zip(COLS,change),saving_pct=-100*change[0]/f.air.mean())


def fit(train,features):
    rules=[("fixed",0,"none"),("fixed",0,"all")]
    for k in features:
        for cut in train[k].quantile([.25,.5,.75]):
            rules.extend([(k,cut,"le"),(k,cut,"gt")])
    best=-np.inf
    selected=None
    for rule in rules:
        gains=[]
        for _,f in train.groupby("model"):
            switch=choices(f,rule)
            if rule[0]!="fixed" and (not .1<=switch.mean()<=.9 or
                    min(f.loc[switch,"day"].nunique(),f.loc[~switch,"day"].nunique())<5):
                break
            d=effect(f,switch)
            if max(d["nh"],d["do"])>1e-9:
                break
            gains.append(d["saving_pct"])
        if len(gains)==2 and min(gains)>best+1e-10:
            best,selected=min(gains),rule
    return selected


def run(root,out):
    data=dataset(root)
    all_days={p:sorted(g.day.unique()) for p,g in data.groupby("prefix")}
    train=data[data.day.isin(all_days[108][:20])]
    test=data[data.day.isin(all_days[108][20:]+all_days[148][20:])].copy()
    assert train.day.max()<test.day.min() and len(train)==1000 and len(test)==2000
    records=[]
    learned=[]
    for name,features in (("fixed",()),("morning",FEATURES),("history",MID)):
        rule=fit(train,features)
        learned.append(dict(method=name,feature=rule[0],threshold=rule[1],side=rule[2]))
        test[name]=choices(test,rule)
        for (p,s,m),f in test.groupby(["prefix","seed","model"]):
            selected=f[name].to_numpy()
            records.append(dict(prefix=p,seed=s,model=m,method=name,n=len(f),selected=selected.sum(),
                                **effect(f,selected)))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(learned).to_csv(out/"rules.csv",index=False)
    test.to_csv(out/"choices.csv",index=False)
    df=pd.DataFrame(records)
    df.to_csv(out/"metrics.csv",index=False)
    keys=["prefix","seed"]
    result=df.groupby(keys+["method"]).saving_pct.min().unstack()
    result["advantage"]=result.history-result.fixed
    result["quality"]=df[df.method=="history"].groupby(keys)[["nh","do"]].max().max(axis=1)<=1e-9
    result["pass"]=(result.history>=.5)&(result.advantage>=.5)&result.quality
    result.to_csv(out/"verdict.csv")
    print(learned,result.groupby("seed")["pass"].all().sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
