"""Measure retained physical control authority as the predicted shortlist widens."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e611 import direct
from e613.gate import score
from e608 import routing

part=direct.part
RANKED=[f"top{k}" for k in range(1,9)]
SCOPES=[*RANKED,"ties","front","unrestricted"]


def nondominated(cost):
    vals=cost.reshape(len(cost),-1)
    less=(vals[:,None]<vals[None,:]).any(axis=-1)
    no_greater=(vals[:,None]<=vals[None,:]).all(axis=-1)
    return ~(less & no_greater).any(axis=0)


def menus(frame,offers,records,predict):
    ix=pd.MultiIndex.from_frame(frame[routing.KEYS])
    previous=records.set_index(routing.KEYS).reindex(ix)
    allowed={name:np.zeros((len(frame),9),bool) for name in SCOPES}
    logs=[]
    for r,row in frame.iterrows():
        if pd.isna(row.program):
            for a in allowed.values():
                a[r,0]=True
            continue
        src=previous.iloc[r]
        keep=1+int(row.program)%8
        anchor=int(src.explicit)
        explicit=np.unique(np.where(offers[r]==0,keep,offers[r]))
        np.testing.assert_array_equal(explicit,list(map(int,str(src.menu).split("|"))))
        cost,_,_=predict(np.datetime64(src.cutoff),int(row.parent),row[part.FIELDS].to_numpy(float),return_costs=True)
        for a in allowed.values():
            a[r,anchor]=True
        allowed["unrestricted"][r,explicit]=True
        ranks,ties,front={},{},{}
        if cost is not None:
            scores={a:score(cost[:,a]) for a in explicit}
            ordered=sorted(explicit,key=lambda a:(scores[a],a!=anchor,a))
            winner=ordered[0]
            assert winner==(int(src.chosen) or keep)
            for k,name in enumerate(RANKED,1):
                allowed[name][r,ordered[:k]]=True
            ranks={a:i for i,a in enumerate(ordered,1)}
            ties={a:scores[a]==scores[winner] for a in ordered}
            front=dict(zip(explicit,nondominated(cost[:,explicit].swapaxes(0,1))))
            for name,values in (("ties",ties),("front",front)):
                allowed[name][r,[a for a in explicit if values[a]]]=True
        else:
            assert src.chosen==src.initial
        for a in explicit:
            logs.append(dict(world=row.world,day=row.day,member=row.member,parent=int(row.parent),cutoff=src.cutoff,
                             action=a,anchor=anchor,rank=ranks.get(a,np.nan),tied=ties.get(a,False),
                             front=front.get(a,False),has_history=cost is not None))
    return allowed,logs


def run(root,pilot):
    predict=direct.neighbors.memory(root)
    recorded=part.read(direct.HERE/"decisions.csv").query("anchor=='constant'")
    reference=part.read(HERE.parent/"e614"/"bounds.csv").set_index(["seed","stage","horizon"])
    bounds,decisions,stats,metrics,witness=[],[],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,offers=routing.bank(root,seed,stage)
            take=recorded.query("seed==@seed and stage==@stage")
            masks,logs=menus(frame,offers,take,predict)
            decisions.extend(dict(seed=seed,stage=stage,**r) for r in logs)
            rr=np.arange(len(frame))
            for name,mask in masks.items():
                for world,(day,_,routes,paths,_) in zip(("raw","refit"),cases):
                    rows=frame[frame.world==world]
                    local=mask[frame.world==world]
                    counts=[]
                    for r in np.flatnonzero(rows.program.notna().to_numpy()):
                        flow=paths[routes[local[r],r],r,:,0]
                        counts.append((local[r].sum(),len(np.unique(flow,axis=0))))
                    stats.append(dict(seed=seed,stage=stage,world=world,scope=name,active=len(counts),
                                      nominal=sum(a for a,b in counts),physical=sum(b for a,b in counts)))
            for horizon in ("original","long"):
                cost=routing.portfolio.support.shared.effects(cases,horizon)
                solved={}
                for name,mask in masks.items():
                    key=dict(seed=seed,stage=stage,horizon=horizon,scope=name)
                    picked=next((p for p in solved.values() if p is not None and mask[rr,p].all()),None)
                    if picked is None:
                        picked=direct.neighbors.feasible(cost,mask)
                    solved[name]=picked
                    bounds.append(dict(**key,feasible=picked is not None))
                    if name in ("top1","unrestricted"):
                        assert (picked is not None)==reference.loc[seed,stage,horizon]["pair" if name=="top1" else "full"]
                    if picked is None:
                        continue
                    assert mask[rr,picked].all()
                    rules=np.column_stack([-np.ones(len(rr)),np.zeros(len(rr)),picked,picked])
                    measured,rows=part.audit(frame,cases,rules,horizon,key)
                    metrics.extend(measured)
                    witness.append(rows)
                possible=[solved[name] is not None for name in RANKED]
                assert possible==sorted(possible)
            if pilot:
                return
    for name,df in (("bounds",pd.DataFrame(bounds)),("menus",pd.DataFrame(decisions)),("sizes",pd.DataFrame(stats)),
                    ("metrics",pd.DataFrame(metrics)),("choices",pd.concat(witness))):
        df.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
