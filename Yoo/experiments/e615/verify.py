"""Verify predicted membership and all feasible schedules using scalar path outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e615 import shortlist
from e581.verify import integrate
from e590.verify import scalar_case

part=shortlist.part
ID=["day","member"]
KEY=["seed","stage","world"]


def verify(root):
    predict=shortlist.direct.neighbors.memory(root)
    menus=part.read(HERE/"menus.csv")
    sensors=part.read(part.late.HERE/"decisions.csv").query("method=='after'").set_index(KEY+ID)
    choices=part.read(HERE/"choices.csv")
    bounds=part.read(HERE/"bounds.csv").set_index(["seed","stage","scope","horizon"])
    metrics=part.read(HERE/"metrics.csv").set_index(["seed","stage","scope","horizon","world","end"])
    counts=choices.groupby(bounds.index.names).size().reindex(bounds.index,fill_value=0)
    np.testing.assert_array_equal(counts,120*bounds.feasible.astype(int))
    checked=0
    for (seed,stage,world),local in menus.groupby(KEY):
        (day,member,routes,paths,neutral),code,parent=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        index=pd.MultiIndex.from_arrays([day,member],names=ID)
        ix=pd.MultiIndex.from_arrays([[seed]*len(rr),[stage]*len(rr),[world]*len(rr),day,member],names=KEY+ID)
        src=sensors.reindex(ix)
        programs=src.program.fillna(0).to_numpy(int)
        masks=routes[27+part.late.options(programs),rr[:,None]]
        offered={s:[{0} for _ in rr] for s in shortlist.SCOPES}
        groups=local.set_index(ID).sort_index()
        for r in rr[code!=0]:
            entries=groups.loc[[index[r]]].set_index("action")
            actions=entries.index.to_list()
            first=entries.iloc[0]
            anchor=int(first.anchor)
            cutoff=np.datetime64(first.cutoff)
            x=src.iloc[r][part.FIELDS].to_numpy(float)
            costs,_,_=predict(cutoff,parent[r],x,return_costs=True)
            ordinary,_=predict(cutoff,parent[r],x)
            eligible=ordinary is not None
            assert entries.has_history.eq(eligible).all()
            for s in shortlist.SCOPES:
                offered[s][r]={anchor}
            offered["unrestricted"][r].update(actions)
            if not eligible:
                continue
            order=sorted(actions,key=lambda a:(ordinary[a],a!=anchor,a))
            for j,a in enumerate(order,1):
                assert j==entries.loc[a,"rank"]
                dominated=any((costs[:,b]<=costs[:,a]).all() and (costs[:,b]<costs[:,a]).any() for b in actions)
                assert bool(entries.loc[a,"front"])!=dominated
                top=ordinary[a]==ordinary[order[0]]
                assert top==entries.loc[a,"tied"]
                if top:
                    offered["ties"][r].add(a)
                if not dominated:
                    offered["front"][r].add(a)
                for k in range(j,9):
                    offered[f"top{k}"][r].add(a)
        g=choices.query("seed==@seed and stage==@stage and world==@world")
        for (scope,horizon),sub in g.groupby(["scope","horizon"]):
            labels=sub.set_index(ID).loc[index,"tail"].to_numpy(int)
            assert all(a in allowed for a,allowed in zip(labels,offered[scope]))
            trace=paths[masks[rr,labels],rr]
            for end in part.late.early.evening.scenarios(horizon):
                base=integrate(neutral,end)
                delta=integrate(trace,end)-base
                saving=-100*delta[0]/base[0]
                assert saving>=.5-1e-9 and (delta[1:]<=part.LIMIT[1:]+1e-9).all()
                row=metrics.loc[seed,stage,scope,horizon,world,end]
                np.testing.assert_allclose([*delta,saving],row[["air","nh","do","mean_nh","saving"]],rtol=0,atol=1e-8)
                checked+=1
    assert checked==len(metrics)
    print(f"Verified {len(menus)} candidate records, {len(choices)} assignments, {checked} physical endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
