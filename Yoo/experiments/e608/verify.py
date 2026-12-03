"""Replay the common routing table from scalar path masks and published policy choices."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e608 import routing
from e590.verify import scalar_case
from e581.verify import integrate

part=routing.part
KEY=["seed","horizon","width","scope"]
TRIAL=["seed","stage","world"]
ID=["day","member"]


def verify(root):
    logs=part.read(HERE/"choices.csv")
    bounds=part.read(HERE/"bounds.csv").set_index(KEY)
    metrics=part.read(HERE/"metrics.csv").set_index(KEY+["stage","world","end"])
    proposals=part.read(HERE.parent/"e607"/"decisions.csv")
    saved=part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    policies={}
    for num,methods in routing.portfolio.SOURCES.items():
        f=part.read(HERE.parent/f"e{num}"/"decisions.csv")
        for m in methods:
            policies[m]=f[f.method==m].set_index(TRIAL+ID)
    common=logs.groupby(KEY+["parent"],dropna=False)[["field","threshold","left","right"]].nunique()
    assert common.eq(1).all().all()
    sizes=logs.groupby(KEY).size().reindex(bounds.index,fill_value=0)
    np.testing.assert_array_equal(sizes,bounds.feasible.astype(int)*240)
    count=0
    for (seed,stage,world),local in logs.groupby(TRIAL):
        (day,member,routes,paths,off),code,parent=scalar_case(root,seed,stage,world)
        idx=pd.MultiIndex.from_arrays([day,member],names=ID)
        ix=pd.MultiIndex.from_arrays([[seed]*len(day),[stage]*len(day),[world]*len(day),day,member],names=TRIAL+ID)
        prior=saved.set_index(TRIAL+ID).reindex(ix)
        program=prior.program.fillna(0).to_numpy(int)
        rr=np.arange(len(day))
        masks=routes[27+part.late.options(program),rr[:,None]]
        panel=np.column_stack([p.reindex(ix)["tail"].fillna(0).to_numpy(int) for p in policies.values()]
                              +[proposals.set_index(TRIAL+ID).reindex(ix).candidate.fillna(0).to_numpy(int)])
        for (horizon,width,scope),g in local.groupby(["horizon","width","scope"]):
            view=g.set_index(ID).loc[idx]
            labels=np.zeros(len(day),int)
            for r in rr[code!=0]:
                rule=view.iloc[r]
                assert parent[r]==rule.parent
                left=rule.field<0 or prior.iloc[r][part.FIELDS[int(rule.field)]]<=rule.threshold
                k=int(rule.left if left else rule.right)
                assert 0<=k<width and k==rule.route
                labels[r]=panel[r,k]
            np.testing.assert_array_equal(labels,view["tail"])
            trace=paths[masks[rr,labels],rr]
            for end in part.late.early.evening.scenarios(horizon):
                delta=integrate(trace,end)-integrate(off,end)
                saving=-100*delta[0]/integrate(off,end)[0]
                recorded=metrics.loc[seed,horizon,width,scope,stage,world,end]
                np.testing.assert_allclose([*delta,saving],recorded[["air","nh","do","mean_nh","saving"]],atol=1e-8,rtol=0)
                assert saving>=.5-1e-9 and (delta[1:]<=part.LIMIT[1:]+1e-9).all()
                count+=1
    assert count==len(metrics)
    print(f"Verified common tables across both periods, {len(logs)} assignments and {count} physical endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
