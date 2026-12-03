"""Locate strictly necessary corrections outside temporally supported aeration plans."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e597 import shared

part,compact = shared.part,shared.compact
PROJECT = "e599_support_limited_tail"


def coverage(frame,history,seed,source):
    support = np.zeros(len(frame),bool)
    past = history if source=="pooled" else history[history.seed==seed]
    dates = pd.to_datetime(past.day)
    for (cutoff,parent),g in frame.dropna(subset=["parent"]).groupby(["cutoff","parent"]):
        eligible = past[(dates+pd.Timedelta(days=1)<pd.Timestamp(cutoff)) & (past.parent==parent)]
        counts = eligible.groupby("world").day.nunique().reindex(["raw","refit"],fill_value=0)
        support[g.index] = counts.min()>=2
    return support


def minimum(cost,changed,covered):
    n = len(cost)
    rr,actions,values,penalties = [],[],[],[]
    for i in range(n):
        p = changed[i] & ~covered[i]
        f = cost[i].reshape(cost.shape[1],-1)
        _,ids = np.unique(np.column_stack((f,p)),axis=0,return_index=True)
        rr.extend([i]*len(ids))
        actions.extend(ids)
        values.extend(f[ids])
        penalties.extend(p[ids])
    vals = np.asarray(values)
    groups = csr_matrix((np.ones(len(rr)),(rr,np.arange(len(rr)))),shape=(n,len(rr)))
    limit = np.tile(part.LIMIT,vals.shape[1]//4)
    result = milp(np.asarray(penalties,float),integrality=np.ones(len(rr)),bounds=Bounds(0,1),
                  constraints=[LinearConstraint(groups,1,1),LinearConstraint(csr_matrix(vals.T),-np.inf,limit)],
                  options=part.late.early.evening.period.grouped.OPTIONS|{"mip_rel_gap":0.})
    if result.status==2:
        return None,None
    assert result.success,result.message
    selected = np.flatnonzero(np.rint(result.x))
    np.testing.assert_array_equal(np.asarray(rr)[selected],np.arange(n))
    ids = np.asarray(actions)[selected]
    count = int(np.sum(changed[np.arange(n),ids]&~covered))
    np.testing.assert_allclose([result.fun,result.mip_dual_bound],count,atol=1e-7,rtol=0)
    return ids,count


def run(root,seed,pilot):
    log = part.read(HERE.parent/"e598"/"decisions.csv")
    donors = log.query("stage=='fit' and method=='keep'")
    activity = part.read(HERE.parent/"e598"/"activity.csv")
    tables = []
    for stage in ("fit","check"):
        f,cases = part.load(root,seed,stage)
        src = log.query("seed==@seed and stage==@stage and method=='keep'")
        f = f.merge(src[["world","day","member","cutoff"]],on=["world","day","member"],how="left",validate="one_to_one")
        changed = []
        for day,_,routes,paths,_ in cases:
            rr = np.arange(len(day))
            trace = paths[routes,rr]
            changed.append((trace[...,0]!=trace[0,:,:,0]).any(2).T)
        tables.append((f.assign(stage=stage),cases,np.vstack(changed)))
    bounds,floors,witness,metrics = [],[],[],[]
    for source,method in (("own","sensor"),("pooled","pooled")):
        covered_by_stage = []
        for frame,_,_ in tables:
            stage = frame.stage.iloc[0]
            covered = coverage(frame,donors,seed,source)
            for world,rows in frame.groupby("world"):
                recorded = activity.query("seed==@seed and stage==@stage and world==@world and method==@method").iloc[0]
                assert covered[rows.index].sum()==recorded.supported
            unsupported = frame[frame.program.notna()&~covered][["world","day","member"]]
            frozen = log.query("seed==@seed and stage==@stage and method==@method").merge(unsupported,on=["world","day","member"])
            assert len(frozen)==len(unsupported) and (frozen["tail"]==0).all()
            covered_by_stage.append(covered)
        for horizon in ("original","long"):
            all_costs,counts = [],[]
            for (frame,cases,changed),covered in zip(tables,covered_by_stage):
                stage = frame.stage.iloc[0]
                cost = shared.effects(cases,horizon)
                all_costs.append(cost)
                key = dict(seed=seed,source=source,horizon=horizon,stage=stage,scope="path")
                ids,count = minimum(cost,changed,covered)
                counts.append(count)
                bounds.append(dict(**key,unrestricted=ids is not None,supported_only=count==0,required=count))
                # Best possible individual metric with every other metric unconstrained.
                best = cost[~covered,0].sum(0)+cost[covered].min(1).sum(0)
                names = [(w,e) for w in ("raw","refit") for e in part.late.early.evening.scenarios(horizon)]
                for (world,end),v in zip(names,best):
                    floors.append(dict(**key,world=world,end=end,max_saving=-v[0],min_nh=v[1],min_do=v[2],min_mean_nh=v[3]))
                if ids is not None:
                    rules = np.column_stack((-np.ones(len(ids)),np.zeros(len(ids)),ids,ids))
                    physical,rows = part.audit(frame,cases,rules,horizon,key)
                    metrics.extend(physical)
                    witness.append(rows.assign(supported=covered,changed=changed[np.arange(len(ids)),ids]))
            combined = pd.concat([f for f,_,_ in tables],ignore_index=True)
            covered = np.concatenate(covered_by_stage)
            combined.loc[~covered,"program"] = np.nan
            a,b = all_costs
            cost = np.concatenate([np.concatenate([a,0*a],axis=2),np.concatenate([0*b,b],axis=2)])
            rules = None
            if all(n==0 for n in counts):
                rules = compact.solve(combined,cost,["parent"],"free",shortlist=True)
                if rules is None:
                    rules = compact.solve(combined,cost,["parent"],"free")
            key = dict(seed=seed,source=source,horizon=horizon,scope="plan")
            bounds.append(dict(**key,stage="both",supported_only=rules is not None))
            if rules is not None:
                for (frame,cases,changed),used in zip(tables,covered_by_stage):
                    stage = frame.stage.iloc[0]
                    physical,rows = part.audit(frame,cases,rules[combined.stage==stage],horizon,key|dict(stage=stage))
                    assert (rows.loc[~used,"tail"]==0).all()
                    metrics.extend(physical)
                    witness.append(rows.assign(supported=used,changed=changed[np.arange(len(frame)),rows["tail"]]))
            if pilot:
                return
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,records in (("bounds",bounds),("floors",floors),("metrics",metrics)):
        pd.DataFrame(records).to_csv(dest/f"{name}.csv",index=False)
    pd.concat(witness).to_csv(dest/"choices.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","floors","metrics","choices"):
            pd.concat([part.read(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
