"""Choose a continuation by its worst paired score change across date deletions."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e621 import recover

METHODS = ("table","full","supported","gate","rerank","matched","count")


def run(root,pilot):
    cases = recover.load(root)
    predict = recover.forecast(cases,methods=("current","history"))
    past = pd.concat([g.dropna(subset=["parent"]) for (_,stage,_),(g,*_) in cases.items() if stage=="fit"])
    dates = past.day.to_numpy(dtype="datetime64[D]")
    original = pd.read_csv(recover.HERE/"decisions.csv").query("method=='history'").set_index(recover.KEY+recover.ID)
    benchmark = pd.read_csv(recover.HERE/"metrics.csv").set_index(recover.KEY+["method","end"])

    @lru_cache(None)
    def history(cutoff,parent):
        select = (dates+1<cutoff) & (past.parent.to_numpy()==parent)
        return np.unique(dates[select])

    records, sensitivity, metrics = [], [], []
    for key,(g,labels,full,_,base) in cases.items():
        seed, stage, world = key
        if pilot and seed!=11:
            continue
        anchor = labels[:,0]
        probs = {name:np.eye(9)[anchor].copy() for name in METHODS}
        eligible = np.zeros(len(g),bool)
        changed = np.zeros(len(g),bool)
        alternate = np.zeros_like(probs["table"])
        for r,row in g.dropna(subset=["parent"]).iterrows():
            keep = anchor[r]
            menu = np.unique(labels[r])
            cutoff = recover.part.late.gate.monday(np.datetime64(row.day if stage=="fit" else g.day.min(),"D"))
            days = history(cutoff,int(row.parent))
            proposal = keep
            scenarios = []
            valid = True
            for omitted in [None,*days]:
                forecasts = predict(cutoff,int(row.parent),row[recover.FEATURES].to_numpy(float),omitted)
                if not forecasts:
                    valid = False
                    break
                violation,air,_,neighbors = recover.scores(forecasts,"history",keep)
                if omitted is None:
                    proposal = min(menu,key=lambda a:(violation[a],air[a],a!=keep,a))
                else:
                    for group in forecasts.values():
                        assert all(str(omitted) not in s.split("|") for s in group[-1])
                paired = np.round(np.stack((violation-violation[keep],air-air[keep]),axis=1),10)
                scenarios.append(paired)
                for a in menu:
                    sensitivity.append(dict(zip(recover.KEY,key)) | dict(day=row.day,member=row.member,
                        omitted="full" if omitted is None else str(omitted),action=a,anchor=keep,
                        d_violation=paired[a,0],d_air=paired[a,1]))
            assert original.loc[(*key,row.day,row.member),"selected"]==proposal
            gate = best = keep
            if valid:
                worst = np.max(scenarios,axis=0)
                best = min(menu,key=lambda a:(*worst[a],a!=keep,a))
                if tuple(worst[proposal]) < (0.,0.):
                    gate = proposal
            selections=dict(full=proposal,supported=proposal if valid else keep,gate=gate,rerank=best)
            for name,action in selections.items():
                probs[name][r] = np.eye(9)[action]
            if valid and len(menu)>1:
                eligible[r] = True
                alternate[r] = np.eye(9)[menu[menu!=keep]].mean(axis=0)
            if best!=keep:
                changed[r] = True
                probs["matched"][r] = alternate[r]
            records.append(dict(zip(recover.KEY,key)) | dict(day=row.day,member=row.member,cutoff=str(cutoff),
                           parent=int(row.parent),dates="|".join(map(str,days)),supported=valid,anchor=keep,
                           menu="|".join(map(str,menu)),**{f"{n}_action":a for n,a in selections.items()}))
        for _,indices in g.groupby("day").indices.items():
            ids = indices[eligible[indices]]
            if len(ids):
                rate = changed[indices].sum()/len(ids)
                probs["count"][ids] = (1-rate)*probs["table"][ids]+rate*alternate[ids]
                np.testing.assert_allclose((1-probs["count"][indices,anchor[indices]]).sum(),changed[indices].sum())
        for method,p in probs.items():
            data=list(recover.mixture.metric_rows(full,base,p,dict(zip(recover.KEY,key))|dict(method=method)))
            if method in ("table","full"):
                reference = "history" if method=="full" else "table"
                for v in data:
                    cols = [*recover.phases.FIELDS,"saving"]
                    np.testing.assert_allclose([v[c] for c in cols],benchmark.loc[(*key,reference,v["end"]),cols].to_numpy(float),rtol=0,atol=1e-8)
            metrics.extend(data)
    result = pd.DataFrame(metrics)
    print(result.query("end==120").groupby(["method","stage"]).agg(passed=("half","sum"),saving=("saving","mean")).round(4).to_string())
    if not pilot:
        for name,data in (("metrics",result),("decisions",records),("sensitivity",sensitivity)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
