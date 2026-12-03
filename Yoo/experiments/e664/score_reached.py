"""Bound the choice of returning or applying a guarded correction on each reached prefix."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from reached import HERE,PROJECT,branches,endpoint,logs,options,policy,validate


def physical(trace,end):
    a,n,o = trace[:,:end].transpose(2,0,1)
    return np.stack([a.sum(axis=1)/4, 15*(n>4).sum(axis=1),
                     15*(o>2).sum(axis=1), n.mean(axis=1)],axis=1)


def evaluate(root):
    inputs = logs()
    prior = pd.read_csv(HERE.parent/"e649/metrics.csv").set_index(policy.KEY+["mode","end"])
    flow = pd.read_csv(HERE.parent/"e662/flow/metrics.csv").query("mode=='joint' and control=='policy'").set_index(policy.KEY+["end"])
    records,events,bounds,witness,hashes,minima = [],[],[],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            cells = {}
            for world in ("raw","refit"):
                key = seed,stage,world
                days,members,code,off,ref,prev,old,arms = branches(root,key,*inputs)
                dest = root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz"
                hashes.append(f"{sha256(dest.read_bytes()).hexdigest()}  {dest.relative_to(root)}")
                with np.load(dest) as ar:
                    trace = ar["trace"]
                    for k,v in (("day",days),("member",members),("code",code),("arms",arms)):
                        np.testing.assert_array_equal(ar[k],v)
                    same = validate(trace,ar["audit"],ar["counts"],code,ref,prev,old)
                tag = dict(zip(policy.KEY,key))
                events.append(tag|dict(active=int((code>0).sum()),different_prefix=int((~same).sum()),
                                       changed_supply=int((ref[:,:,0]!=trace[:,:,0]).any(axis=1).sum()),
                                       novel_supply=int(((~same)&(ref[:,:,0]!=trace[:,:,0]).any(axis=1)).sum())))
                for prefix,pair in (("flow",(ref,trace)),("old",(prev,old))):
                    paths = np.stack(pair)
                    cells[world,prefix] = (days,members,off,paths,
                                           options.first.prefix.step.capacity.contributions(paths,off))
                    optimistic = cells[world,prefix][-1].min(axis=1).sum(axis=0)
                    for end,cost in zip(policy.first.ENDS,optimistic):
                        minima.append(tag|dict(prefix=prefix,end=end,best_saving=-cost[0],
                                                min_nh=cost[1],min_do=cost[2],min_mean_nh=cost[3]))
                    candidates = dict(release=pair[0],correct=pair[1])
                    if prefix=="flow":
                        candidates["original"] = np.where(arms[:,None,None]==6,trace,ref)
                    for mode,path in candidates.items():
                        for end in policy.first.ENDS:
                            base = physical(off,end).mean(axis=0)
                            diff = physical(path,end).mean(axis=0)-base
                            saving = -100*diff[0]/base[0]
                            passed = saving>=.5-1e-8 and (diff[1:]<=policy.LIMIT[1:]+1e-8).all()
                            records.append(tag|dict(prefix=prefix,mode=mode,end=end,saving=saving,half=passed)
                                           |dict(zip(policy.first.FIELDS,diff)))
                            row = None
                            if prefix=="old":
                                row = prior.loc[(*key,{"release":"base","correct":"fixed"}[mode],end)]
                            elif mode=="original":
                                row = flow.loc[(*key,end)]
                            if row is not None:
                                np.testing.assert_allclose(row[[*policy.first.FIELDS,"saving"]].to_numpy(float),
                                                           np.r_[diff,saving],atol=1e-8,rtol=0)
            for prefix in ("flow","old"):
                for scope,worlds in (("raw",("raw",)),("refit",("refit",)),("paired",("raw","refit"))):
                    first = cells[worlds[0],prefix]
                    for world in worlds:
                        for a,b in zip(cells[world,prefix][:2],first[:2]):
                            np.testing.assert_array_equal(a,b)
                    cost = np.concatenate([cells[w,prefix][-1] for w in worlds],axis=2)
                    rr = np.arange(len(cost))
                    penalty = np.zeros((len(cost),2),bool)
                    penalty[:,1] = True
                    arms,minimum = options.first.prefix.omissions.solve(cost,penalty)
                    # Independent binary program using only the incremental effects of switching.
                    shift = (cost[:,1]-cost[:,0]).reshape(len(cost),-1)
                    cap = np.tile(policy.LIMIT,cost.shape[2])-cost[:,0].sum(axis=0).ravel()
                    direct = milp(np.ones(len(cost)),integrality=np.ones(len(cost)),bounds=Bounds(0,1),
                                  constraints=LinearConstraint(shift.T,-np.inf,cap), options={"mip_rel_gap":0.})
                    assert direct.status in (0,2) and direct.success==(arms is not None)
                    info = dict(seed=seed,stage=stage,prefix=prefix,scope=scope)
                    bounds.append(info|dict(possible=arms is not None,minimum_correct=minimum))
                    if arms is None:
                        continue
                    assert abs(direct.fun-minimum)<1e-7 and arms.sum()==minimum
                    for d,m,a in zip(*first[:2],arms):
                        witness.append(info|dict(day=d,member=m,correct=int(a)))
                    for world in worlds:
                        _,_,off,paths,_ = cells[world,prefix]
                        for end in policy.first.ENDS:
                            diff = physical(paths[arms,rr],end).mean(axis=0)-physical(off,end).mean(axis=0)
                            saving = -100*diff[0]/physical(off,end)[:,0].mean()
                            assert saving>=.5-1e-7 and (diff[1:]<=policy.LIMIT[1:]+1e-7).all()
                            records.append(info|dict(world=world,mode="oracle_"+scope,end=end,saving=saving,half=True)
                                           |dict(zip(policy.first.FIELDS,diff)))
    cert = pd.DataFrame(bounds)
    pivot = cert.pivot(index=["prefix","seed","stage"],columns="scope",values="possible")
    pivot["free"] = pivot.raw & pivot.refit
    summary = pivot[["free","paired"]].stack().unstack("stage")
    summary["both"] = summary.all(axis=1)
    print(summary.groupby(["prefix","scope"]).sum(),flush=True)
    for name,data in (("bounds",cert),("by_seed",summary.reset_index()),("metrics",records),
                      ("events",events),("minima",minima),("choices",witness)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
