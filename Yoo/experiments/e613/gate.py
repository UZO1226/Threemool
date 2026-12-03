"""Use rolling out-of-week physical prediction errors to accept or veto a proposed switch."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e611 import direct

part=direct.part
WORLDS=("raw","refit")
ENDS=(95,120)
METHODS=("table","original","zero","menu","selected")


def calibration():
    records=part.read(HERE.parent/"e612"/"alternatives.csv").query("stage=='fit' and switch and action!=anchor").copy()
    fields=list(direct.FIELDS)
    records[fields]-=records[["pred_"+k for k in fields]].to_numpy()
    keys=["world","day","seed","member","end"]
    # One vote per switched state, then one vote per calendar date.
    menu=records.groupby(keys)[fields].mean().reset_index()
    selected=records.loc[records.selected,keys+fields]
    assert not selected.duplicated(keys).any() and len(menu)==len(selected)
    daily={name:d.groupby(["day","world","end"])[fields].mean() for name,d in (("menu",menu),("selected",selected))}
    cells=daily["menu"].reset_index()
    common=cells.groupby("day").size()
    days=common.index[common==len(WORLDS)*len(ENDS)]
    @lru_cache(None)
    def estimate(cutoff):
        passed=days[days.to_numpy(dtype="datetime64[D]")+1<cutoff]
        if len(passed)<2:
            return list(passed),{}
        out={}
        for method,d in daily.items():
            array=d.loc[passed].groupby(["world","end"]).mean().loc[pd.MultiIndex.from_product([WORLDS,ENDS])]
            out[method]=array.to_numpy().reshape(2,2,4)
        out["zero"]=np.zeros((2,2,4))
        return list(passed),out
    return estimate


def score(values):
    norm=(values.reshape(1,4,4)-part.LIMIT)/part.late.tree.SCALE
    violation,air=part.late.tree.direct.scores(norm)
    return violation.item(),air.item()


def run(root,pilot):
    predict=direct.neighbors.memory(root)
    bias=calibration()
    records=part.read(direct.HERE/"decisions.csv").query("anchor=='constant'")
    original=part.read(direct.HERE/"metrics.csv").query("anchor=='constant'").set_index(["seed","stage","world","method","end"])
    logs,metrics,profiles=[],[],{}
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,_=direct.online.routing.bank(root,seed,stage)
            for world,case in zip(WORLDS,cases):
                day,member,_,_,_=case
                rr=np.arange(len(day))
                f=frame[frame.world==world].reset_index(drop=True)
                active=rr[f.program.notna().to_numpy()]
                src=records.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"])
                anchors=np.zeros(len(rr),int)
                proposed=np.zeros(len(rr),int)
                decisions={m:np.zeros(len(rr),int) for m in METHODS}
                key=dict(seed=seed,stage=stage,world=world)
                for r in active:
                    row=src.loc[day[r],member[r]]
                    field=f.iloc[r]
                    cutoff=np.datetime64(row.cutoff,"D")
                    costs,base,_=predict(cutoff,int(field.parent),field[part.FIELDS].to_numpy(float),return_costs=True)
                    history,offsets=bias(cutoff)
                    if offsets and str(cutoff) not in profiles:
                        profiles[str(cutoff)]=[dict(cutoff=str(cutoff),days=len(history),latest=history[-1],
                            method=m,world=w,end=e,**dict(zip(direct.FIELDS,arr[i,j])))
                            for m,arr in offsets.items() for i,w in enumerate(WORLDS) for j,e in enumerate(ENDS)]
                    anchor=int(row.initial)
                    anchors[r]=anchor
                    proposed[r]=int(row.chosen)
                    explicit=int(row.explicit)
                    best=int(row.chosen) or 1+int(field.program)%8
                    if costs is not None:
                        menu=list(map(int,str(row.menu).split("|")))
                        assert best==min(menu,key=lambda a:(score(costs[:,a]),a!=explicit,a))
                    for m in METHODS:
                        accept=m=="original" and best!=explicit
                        if best!=explicit and m in offsets:
                            change=offsets[m].copy()
                            change[...,0]*=100/base
                            accept=score(costs[:,best]+change)<score(costs[:,explicit])
                        decisions[m][r]=proposed[r] if accept else anchor
                    assert not offsets or decisions["zero"][r]==proposed[r]
                    logs.append(dict(**key,day=day[r],member=member[r],cutoff=str(cutoff),days=len(history),
                                     latest=history[-1] if history else "",supported=row.supported,initial=anchor,
                                     **{m:int(d[r]) for m,d in decisions.items()}))
                probs={m:np.eye(9)[d] for m,d in decisions.items()}
                prob=probs["table"].copy()
                for date in np.unique(day):
                    ix=rr[(day==date)&(proposed!=anchors)]
                    if not len(ix):
                        continue
                    q=np.mean(decisions["selected"][ix]!=anchors[ix])
                    prob[ix]=(1-q)*probs["table"][ix]+q*probs["original"][ix]
                probs["random_count"]=prob
                rows=direct.neighbors.evaluate(case,probs,key)
                for row in rows:
                    if row["method"] in ("table","original"):
                        earlier=original.loc[seed,stage,world,"table" if row["method"]=="table" else "all",row["end"]]
                        cols=[*direct.FIELDS,"saving"]
                        np.testing.assert_allclose([row[k] for k in cols],earlier[cols].to_numpy(float),rtol=0,atol=1e-8)
                metrics.extend(rows)
                if pilot:
                    return
    for name,data in (("decisions",logs),("metrics",metrics),("bias",[record for rows in profiles.values() for record in rows])):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
