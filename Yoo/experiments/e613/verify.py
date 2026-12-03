"""Audit prequential offsets, deterministic gates and exact count-matched outcomes."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e613 import gate
from e581.verify import integrate
from e590.verify import scalar_case
from e592.verify import match

part=gate.part


def offsets():
    choices=part.read(gate.direct.HERE/"decisions.csv").query("stage=='fit' and anchor=='constant' and initial!=chosen")
    key=["day","world","seed","member"]
    measured=part.read(gate.direct.HERE/"gaps.csv").query("stage=='fit' and anchor=='constant'").merge(choices[key],on=key,validate="many_to_one")
    actual=part.read(HERE.parent/"e612"/"alternatives.csv").query("stage=='fit' and switch and anchor!=action")
    fields=list(gate.direct.FIELDS)
    lookup={}
    for mode,data in (("menu",actual),("selected",measured)):
        diff=data[fields].to_numpy()-data[["pred_"+k for k in fields]].to_numpy()
        d=data[key+["end"]].copy()
        d[fields]=diff
        paths=d.groupby(key+["end"])[fields].mean()
        lookup[mode]=paths.groupby(["world","end","day"]).mean()
    return lookup


def verify(root):
    profile=part.read(HERE/"bias.csv")
    available=offsets()
    for row in profile.itertuples(index=False):
        src=available["selected" if row.method=="zero" else row.method]
        days=[set(src.loc[w,e].index) for w in gate.WORLDS for e in gate.ENDS]
        mature=[d for d in set.intersection(*days) if np.datetime64(d)+1<np.datetime64(row.cutoff)]
        assert len(mature)==row.days and max(mature)==row.latest
        exact=src.loc[row.world,row.end].loc[sorted(mature)].to_numpy().mean(axis=0)
        np.testing.assert_allclose([getattr(row,k) for k in gate.direct.FIELDS],exact if row.method!="zero" else 0,atol=1e-8,rtol=0)
    costs=gate.direct.neighbors.memory(root)
    sensors=part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    log=part.read(HERE/"decisions.csv")
    original=part.read(gate.direct.HERE/"decisions.csv").query("anchor=='constant'")
    metrics=part.read(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    n=0
    for (seed,stage,world),g in log.groupby(["seed","stage","world"]):
        (day,member,routes,paths,off),code,parent=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        idx=pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        def align(df):
            return df.query("seed==@seed and stage==@stage and world==@world",
                            local_dict=dict(seed=seed,stage=stage,world=world)).set_index(["day","member"]).reindex(idx)
        change=align(g)
        before=align(original)
        obs=align(sensors)
        programs=obs.program.fillna(0).to_numpy(int)
        mask=routes[27+part.late.options(programs),rr[:,None]]
        labels={m:change[m].fillna(0).to_numpy(int) for m in gate.METHODS}
        np.testing.assert_array_equal(labels["table"],before.initial.fillna(0))
        np.testing.assert_array_equal(labels["original"],before.chosen.fillna(0))
        for r in rr[(labels["table"]!=labels["original"])]:
            row=change.iloc[r]
            pred,volume,_=costs(np.datetime64(row.cutoff),int(parent[r]),obs.iloc[r][part.FIELDS].to_numpy(float),return_costs=True)
            raw=labels["original"][r]
            query=raw or 1+programs[r]%8
            table=labels["table"][r]
            base=table or 1+programs[r]%8
            for method in ("menu","selected","zero"):
                q=profile[(profile.cutoff==row.cutoff)&(profile.method==method)]
                action=table
                if len(q):
                    bias=q.set_index(["world","end"]).loc[pd.MultiIndex.from_product([gate.WORLDS,gate.ENDS]),list(gate.direct.FIELDS)].to_numpy().reshape(2,2,4)
                    restored=pred[:,query].copy()
                    restored[...,0]*=volume/100
                    restored+=bias
                    restored[...,0]*=100/volume
                    if gate.score(restored)<gate.score(pred[:,base]):
                        action=raw
                assert labels[method][r]==action
        for end in gate.ENDS+(191,):
            base=integrate(off,end)
            for method,pick in labels.items():
                match(integrate(paths[mask[rr,pick],rr],end),base,metrics.loc[seed,stage,world,method,end])
                n+=1
            total=np.zeros(4)
            for date in np.unique(day):
                ix=rr[day==date]
                changeable=np.flatnonzero(labels["original"][ix]!=labels["table"][ix])
                count=np.sum(labels["selected"][ix]!=labels["table"][ix])
                values=[]
                for subset in combinations(changeable,count):
                    a=labels["table"][ix].copy()
                    ids=np.array(subset,dtype=int)
                    a[ids]=labels["original"][ix[ids]]
                    values.append(integrate(paths[mask[ix,a],ix],end))
                total+=len(ix)/len(rr)*np.mean(values,axis=0)
            match(total,base,metrics.loc[seed,stage,world,"random_count",end])
            n+=1
    assert n==len(metrics)==360
    print(f"Verified {len(profile)} calibration rows, {len(log)} decisions and {n} physical endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
