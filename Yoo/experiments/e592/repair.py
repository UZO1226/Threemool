"""Locate the earliest necessary correction of a frozen sensor-based aeration policy."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590 import early

SCOPES={"none":[0],"early":[0,9,18,27],"later":list(range(9)),"both":list(range(36))}


def case(root,seed,stage,world,decisions):
    day,member,routes,paths,off=early.expanded_case(root,seed,stage,world)
    sub=decisions.query("stage==@stage and world==@world")
    index=pd.MultiIndex.from_arrays([day,member]).get_indexer(pd.MultiIndex.from_frame(sub[["day","member"]]))
    assert (index>=0).all()
    rr=np.arange(len(day))
    preferred=np.zeros(len(rr),int)
    preferred[index]=sub.program
    alternatives=[]
    for first in range(4):
        for tail in range(9):
            f=preferred//8 if first==0 else first-1
            k=preferred%8 if tail==0 else tail-1
            alternatives.append(routes[27+8*f+k,rr])
    masks=np.stack(alternatives)
    with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as src:
        code=src["code"]
    step=np.where(code>0,14+6*((code-1)//3),0)
    changed=paths[masks,rr,step,0]!=paths[masks[0],rr,step,0]
    assert not changed[:9].any()
    return (day,member,masks,paths,off),changed.T


def fewest(table, change):
    costs=[]; flips=[]; rows=[]; labels=[]
    for i,cell in enumerate(table):
        _,ix=np.unique(np.column_stack((cell.reshape(len(cell),-1),change[i])),axis=0,return_index=True)
        costs.extend(cell[ix]); flips.extend(change[i,ix]); rows.extend([i]*len(ix)); labels.extend(ix)
    cost=np.asarray(costs).reshape(len(rows),-1)
    limit=np.tile([-.5,0.,0.,.05],table.shape[2])
    groups=csr_matrix((np.ones(len(rows)),(rows,np.arange(len(rows)))),shape=(len(table),len(rows)))
    result=milp(np.asarray(flips,float),integrality=np.ones(len(rows)),bounds=Bounds(0.,1.),
                constraints=[LinearConstraint(groups,1,1),LinearConstraint(csr_matrix(cost.T),-np.inf,limit)],
                options=early.evening.period.grouped.OPTIONS | {"mip_rel_gap":0.})
    if result.status==2:
        return None,None
    assert result.success,result.message
    idx=np.flatnonzero(result.x.round())
    np.testing.assert_array_equal(np.asarray(rows)[idx],np.arange(len(table)))
    ids=np.asarray(labels)[idx]
    changes=int(change[np.arange(len(ids)),ids].sum())
    np.testing.assert_allclose([result.fun,result.mip_dual_bound],changes,atol=1e-7,rtol=0)
    return ids,changes


def run(root,seed,pilot):
    decisions=pd.read_csv(HERE.parent/"e591"/"decisions.csv").query("seed==@seed and method=='free_tree'")
    baseline=pd.read_csv(HERE.parent/"e591"/"metrics.csv").query("seed==@seed and method=='free_tree'")
    prior=pd.read_csv(early.HERE/"bounds.csv").query("seed==@seed and scope=='simple_only'").set_index(["stage","horizon"])
    bounds,metrics,witness=[],[],[]
    for stage in ("fit","check"):
        parts=[case(root,seed,stage,w,decisions) for w in early.authority.dose.pi.WORLDS]
        cases=[p[0] for p in parts]
        change=parts[0][1]|parts[1][1]
        day,member=cases[0][:2]
        for horizon in ("original","long"):
            effects=np.concatenate([early.evening.effects(c,horizon) for c in cases],axis=2)
            scores={}
            for name in (*SCOPES,"fewest"):
                key=dict(seed=seed,stage=stage,horizon=horizon,scope=name)
                count=None
                if name=="fewest":
                    ids,count=fewest(effects,change)
                    assert (ids is not None)==(scores["both"]>=.5-1e-8)
                    if count is not None:
                        assert (count==0)==(scores["later"]>=.5-1e-8)
                elif name=="none":
                    ids=np.zeros(len(day),int)
                else:
                    allow=np.zeros(effects.shape[:2],bool)
                    allow[:,SCOPES[name]]=True
                    ids,best=early.evening.period.optimize(effects,allow)
                safe=False; saving=np.nan
                if ids is not None:
                    rec=early.evening.audit(cases,ids,horizon,key)
                    safe=all(v["water"] for v in rec)
                    saving=min(v["saving"] for v in rec)
                    if name=="none":
                        for v in rec:
                            old=baseline[(baseline.stage==stage)&(baseline.world==v["world"])&(baseline.end==v["end"])].iloc[0]
                            cols=["air","nh","do","mean_nh","saving"]
                            np.testing.assert_allclose([v[c] for c in cols],old[cols].to_numpy(float),atol=1e-8,rtol=0)
                    elif name=="fewest":
                        assert safe and saving>=.5-1e-8
                    else:
                        assert safe
                        np.testing.assert_allclose(saving,best,atol=2e-7,rtol=0)
                    witness.extend(dict(**key,day=d,member=m,override=i,changed=ch) for d,m,i,ch in
                                   zip(day,member,ids,change[np.arange(len(ids)),ids]))
                    metrics.extend(rec)
                scores[name]=saving if safe else -np.inf
                bounds.append(dict(**key,water=safe,half=safe and saving>=.5-1e-8,saving=saving,minimum_changes=count))
            assert scores["both"]+2e-7>=max(scores["early"],scores["later"],prior.loc[stage,horizon].saving)
        if pilot:
            return
    dest=root/"e592_early_repair"/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in (("metrics",metrics),("bounds",bounds),("choices",witness)):
        pd.DataFrame(data).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","bounds","choices"):
            pd.concat([pd.read_csv(a.root/"e592_early_repair"/f"s{s}"/f"{name}.csv",float_precision="round_trip") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
