"""Pick one daily scale using a morning-only policy tree and fixed controls."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e255"))
from portfolio import SCALES, WORLDS, arrays, contrast

FEATURES = ("nh4", "max_do", "q_in", "temp")
RAW = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv")


def morning(root,prefix):
    data=pd.read_pickle(root / f"e139/main/prefix{prefix}/prepared/data.pkl")
    days=data["days"]["val"]
    frame=data["data"].loc[days[0]:days[-1]]
    initial=frame.loc[~frame.index.normalize().duplicated()].copy()
    raw=pd.read_csv(RAW,sep="\t",parse_dates=["DATETIME"]).set_index("DATETIME").loc[initial.index]
    before=["nh4","do1","do2","do3","q_in","temp"]
    original=["NH4","DO_1","DO_2","DO_3","Q_inf","Temp"]
    np.testing.assert_allclose(initial[before],raw[original],atol=1e-9,rtol=0)
    initial["max_do"]=initial[["do1","do2","do3"]].max(axis=1)
    initial.index=initial.index.strftime("%Y-%m-%d")
    assert list(initial.index)==list(days)
    return initial[list(FEATURES)]


def actions(frame,rule):
    field,cut,left,right=rule
    if field=="fixed":
        return np.full(len(frame),left)
    return np.where(frame[field]<=cut,left,right)


def fit(frame,v,stump):
    rules=[("fixed",0,i,i) for i in range(len(SCALES))]
    if stump:
        for field in FEATURES:
            for cut in frame[field].quantile([.25,.5,.75]):
                count=(frame[field]<=cut).sum()
                if min(count,len(frame)-count)>=5:
                    rules.extend((field,cut,l,r) for l,r in product(range(5),repeat=2) if l!=r)
    best=-np.inf
    selected=None
    for rule in rules:
        ix=actions(frame,rule)
        g,d=contrast(v,np.eye(5)[ix])
        if d[:,1:].max()<=1e-9 and g.min()>best+1e-10:
            best,selected=g.min(),rule
    assert selected is not None
    return selected


def run(root,out):
    source=pd.read_csv(root/"e255_portfolio/daily.csv")
    sensors={p:morning(root,p) for p in (108,148)}
    records=[]
    rules=[]
    choices=[]
    for seed in range(10,15):
        train=sensors[108].iloc[:20]
        group=source[source.seed.eq(seed)]
        v=arrays(group[group.day.isin(train.index)])
        shifted=train.iloc[np.roll(np.arange(len(train)),7)].set_axis(train.index)
        for name,rule in (("fixed",fit(train,v,False)),("morning",fit(train,v,True)),("shift",fit(shifted,v,True))):
            field,cut,left,right=rule
            rules.append(dict(seed=seed,method=name,feature=field,threshold=cut,left=SCALES[left],right=SCALES[right]))
            for prefix,obs in sensors.items():
                test=obs.iloc[20:]
                assert max(train.index)<min(test.index)
                vals=arrays(group[group.day.isin(test.index)])
                idx=actions(test,rule)
                gain,diff=contrast(vals,np.eye(len(SCALES))[idx])
                for day,arm in zip(test.index,idx):
                    choices.append(dict(prefix=prefix,seed=seed,method=name,day=day,scale=SCALES[arm]))
                for j,m in enumerate(WORLDS):
                    records.append(dict(prefix=prefix,seed=seed,method=name,model=m,saving_pct=gain[j],
                                        air=diff[j,0],nh=diff[j,1],do=diff[j,2]))
    out.mkdir(exist_ok=True,parents=True)
    m=pd.DataFrame(records)
    m.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(rules).to_csv(out/"rules.csv",index=False)
    pd.DataFrame(choices).to_csv(out/"choices.csv",index=False)
    groups=["prefix","seed","method"]
    score=m.groupby(groups).saving_pct.min().unstack()
    score["advantage"]=score.morning-score.fixed
    score["quality"]=m.query("method=='morning'").groupby(groups[:2])[["nh","do"]].max().max(axis=1)<=1e-9
    score["pass"]=score.quality & (score.morning>=.5)&(score.advantage>=.5)
    score.to_csv(out/"verdict.csv")
    print(score.round(2).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
