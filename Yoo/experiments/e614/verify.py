"""Audit oracle witnesses against independent scalar paths and original routed proposals."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e614 import binary
from e581.verify import integrate
from e590.verify import scalar_case

part=binary.part
TRIAL=["seed","stage","world"]
ID=["day","member"]


def archived():
    ex=binary.direct.HERE.parent
    g=part.read(binary.direct.HERE/"decisions.csv").query("anchor=='constant'").set_index(TRIAL+ID)
    sources=[g.initial,g.chosen]
    for number,methods in binary.routing.portfolio.SOURCES.items():
        f=part.read(ex/f"e{number}"/"decisions.csv")
        sources.extend(f[f.method==m].set_index(TRIAL+ID)["tail"] for m in methods)
    sources.append(part.read(ex/"e607"/"decisions.csv").set_index(TRIAL+ID).candidate)
    return pd.concat(sources,axis=1)


def verify(root):
    w=part.read(HERE/"choices.csv")
    b=part.read(HERE/"bounds.csv").set_index(["seed","stage","horizon"])
    metrics=part.read(HERE/"metrics.csv").set_index(["seed","stage","horizon","scope","world","end"])
    g=part.read(part.late.HERE/"decisions.csv").query("method=='after'").set_index(TRIAL+ID)
    offers=archived()
    n=0
    for scope,s in w.groupby("scope"):
        count=s.groupby(b.index.names).size().reindex(b.index,fill_value=0)
        np.testing.assert_array_equal(count,120*b[scope].astype(int))
        outside=s.groupby(b.index.names).outside.sum()
        if scope=="full":
            np.testing.assert_array_equal(outside,b.loc[outside.index,"minimum"])
        else:
            assert not outside.any()
    for (seed,stage,world),local in w.groupby(TRIAL):
        (day,member,routes,paths,off),_,_=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        index=pd.MultiIndex.from_arrays([day,member],names=ID)
        ix=pd.MultiIndex.from_arrays([[seed]*len(rr),[stage]*len(rr),[world]*len(rr),day,member],names=TRIAL+ID)
        prog=g.reindex(ix).program.fillna(0).to_numpy(int)
        labels=offers.reindex(ix).fillna(0).to_numpy(int)
        masks=routes[27+part.late.options(prog),rr[:,None]]
        first,other=[paths[masks[rr,labels[:,i]],rr,:,0] for i in (0,1)]
        for (horizon,scope),block in local.groupby(["horizon","scope"]):
            row=block.set_index(ID).loc[index]
            tail=labels[rr,row.slot.to_numpy(int)]
            np.testing.assert_array_equal(tail,row["tail"])
            trace=paths[masks[rr,tail],rr]
            np.testing.assert_array_equal((trace[:,:,0]!=first).any(1)&(trace[:,:,0]!=other).any(1),row.outside)
            if scope=="pair":
                assert (row.slot<2).all()
            for end in part.late.early.evening.scenarios(horizon):
                base=integrate(off,end)
                dif=integrate(trace,end)-base
                saving=-100*dif[0]/base[0]
                target=metrics.loc[seed,stage,horizon,scope,world,end]
                np.testing.assert_allclose([*dif,saving],target[["air","nh","do","mean_nh","saving"]],rtol=0,atol=1e-8)
                assert saving>=.5-1e-9 and (dif[1:]<=part.LIMIT[1:]+1e-9).all()
                n+=1
    assert n==len(metrics)
    print(f"Verified {len(w)} assignments and {n} endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
