"""Pair warnings and first executed changes with their no-late-control outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SOURCE="e491_two_limit_late_control"
OUT="e493_warning_and_response"
LIMIT=np.array([4.,2.])
NAMES=("nh","do")


def cells(pred,truth,mask):
    p,y=pred[mask],truth[mask]
    return dict(n=len(p),hit=int((p&y).sum()),false_alarm=int((p&~y).sum()),
                missed=int((~p&y).sum()),correct_rejection=int((~p&~y).sum()))


def examine(root,seed,stage,world):
    folder=root/SOURCE/f"s{seed}"
    prefix=f"{stage}_{world}"
    with np.load(folder/f"{prefix}_original.npz") as f:
        parent,code,day,member=(f[k] for k in ("trace","code","day","member"))
    first_allowed=np.where(code>0,26+6*((code-1)//3),120)
    time=np.arange(120)
    eligible=(time>=first_allowed[:,None])&(time<95)
    before=np.roll(parent[:,:,1:].astype(np.float32).astype(float),1,axis=1)
    older=np.roll(before,1,axis=1)
    reference=parent[:,:,1:]>LIMIT
    forecasts,events=[],[]
    for method in ("level","trend"):
        score=before if method=="level" else before+np.maximum(before-older,0.)
        high=score>LIMIT
        warning=high&~high[:,:,::-1]
        ctx=dict(seed=seed,stage=stage,world=world,method=method)
        for k,measure in enumerate(NAMES):
            for population,mask in (("all",eligible),("new",eligible & (before[:,:,k]<=LIMIT[k]))):
                forecasts.append(dict(**ctx,measure=measure,population=population,
                                      **cells(warning[:,:,k],reference[:,:,k],mask)))
        with np.load(folder/f"{prefix}_{method}.npz") as f:
            actual,selected=f["trace"],f["selected"]
            for key,values in (("code",code),("day",day),("member",member)):
                np.testing.assert_array_equal(f[key],values)
        changed=(actual!=parent).any(2)
        first=np.where(changed.any(1),changed.argmax(1),120)
        logged=np.where(selected.any(1),selected.argmax(1),120)
        np.testing.assert_array_equal(first,logged)
        for row in np.flatnonzero(first<120):
            t=first[row]
            assert eligible[row,t]
            flow=actual[row,t,0]-parent[row,t,0]
            k=0 if flow>0 else 1
            assert flow!=0 and warning[row,t,k]
            for length,end in (("first",t+1),("hour",t+4),("carry",120)):
                for side,idx in (("target",k),("other",1-k)):
                    original=reference[row,t:end,idx]
                    corrected=actual[row,t:end,idx+1]>LIMIT[idx]
                    removed=int((original&~corrected).sum())
                    added=int((~original&corrected).sum())
                    assert added-removed==int(corrected.sum())-int(original.sum())
                    events.append(dict(**ctx,day=day[row],member=member[row],step=t,action=("raise","cut")[k],
                                       length=length,side=side,measure=NAMES[idx],steps=end-t,removed=removed,added=added,
                                       common=int((corrected&original).sum()),baseline=int(original.sum()),
                                       flow_m3=.25*(actual[row,t:end,0]-parent[row,t:end,0]).sum()))
    return forecasts,events


def run(root,seed,pilot=False):
    forecasts,events=[],[]
    for stage in (("fit",) if pilot else ("fit","check")):
        for world in ("raw","refit"):
            c,e=examine(root,seed,stage,world)
            forecasts.extend(c)
            events.extend(e)
    counts=pd.DataFrame(forecasts)
    assert (counts[['hit','false_alarm','missed','correct_rejection']].sum(axis=1)==counts.n).all()
    for _,group in counts.groupby(["stage","world","measure","population"]):
        assert group.n.nunique()==1 and (group.hit+group.missed).nunique()==1
    if pilot:
        assert events
        return
    path=root/OUT/f"s{seed}"
    path.mkdir(parents=True,exist_ok=True)
    counts.to_csv(path/"warnings.csv",index=False)
    pd.DataFrame(events).to_csv(path/"changes.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("warnings","changes"):
            data=pd.concat([pd.read_csv(a.root/OUT/f"s{s}"/f"{name}.csv") for s in range(10,15)],ignore_index=True)
            if name=="changes":
                data=data.groupby(["seed","stage","world","method","action","side","measure","length"]).agg(
                    paths=("step","size"),steps=("steps","sum"),removed=("removed","sum"),added=("added","sum"),
                    common=("common","sum"),baseline=("baseline","sum"),flow_m3=("flow_m3","sum")).reset_index()
            data.to_csv(HERE/f"{name}.csv",index=False)
