"""Check fixed-prefix continuation bounds on paired raw and refit trajectories."""
from hashlib import sha256
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from followup import HERE,PROJECT,context,policy,reached
from e652.repair_bounds import substitute

ENDS = policy.first.ENDS
FIELDS = policy.first.FIELDS
MENUS = {"fixed_second":(0,1),"release":(0,2),"crossed":(0,1,2,3)}


def load(root,key,inputs):
    days,members,code,current,neutral,original,corrected,other = context(root,key,inputs)
    dest = root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz"
    with np.load(dest) as f:
        for k,v in (("day",days),("member",members),("code",code),("current",current)):
            np.testing.assert_array_equal(f[k],v)
        trace = f["trace"]
        reached.validate(trace,f["audit"],f["counts"],code,other,original,corrected)
    paths = np.stack([original,corrected,other,trace])
    cost = reached.options.first.prefix.step.capacity.contributions(paths,neutral)
    independent = []
    for end in ENDS:
        base = policy.first.costs(neutral,end)
        actual = np.stack([policy.first.costs(p,end) for p in paths],axis=1)
        diff = (actual-base[:,None])/len(days)
        diff[...,0] *= 100/base[:,0].mean()
        independent.append(diff)
    np.testing.assert_allclose(cost,np.stack(independent,axis=2),atol=1e-9)
    return days,members,current%2,neutral,paths,cost,dest


def run(root):
    inputs = reached.logs()
    prior = pd.read_csv(HERE.parent/"e664/bounds.csv").query("prefix=='flow'").set_index(["seed","stage","scope"])
    floors = pd.read_csv(HERE.parent/"e664/minima.csv").query("prefix=='flow'").set_index(policy.KEY+["end"])
    results, minima, witnesses, metrics, hashes = [],[],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            cells = {w:load(root,(seed,stage,w),inputs) for w in ("raw","refit")}
            for w,(days,members,bit,neutral,paths,cost,dest) in cells.items():
                hashes.append(f"{sha256(dest.read_bytes()).hexdigest()}  {dest.relative_to(root)}")
                for name,ids in MENUS.items():
                    for end,v in zip(ENDS,cost[:,ids].min(axis=1).sum(axis=0)):
                        out = [-v[0],*v[1:]]
                        cols = ["best_saving","min_nh","min_do","min_mean_nh"]
                        minima.append(dict(seed=seed,stage=stage,world=w,menu=name,end=end)|dict(zip(cols,out)))
                        if name=="fixed_second":
                            np.testing.assert_allclose(out,floors.loc[(seed,stage,w,end),cols].to_numpy(float),atol=1e-9)
            np.testing.assert_array_equal(cells["raw"][:2],cells["refit"][:2])
            for scope,worlds in (("raw",["raw"]),("refit",["refit"]),("paired",["raw","refit"]),
                                 ("absolute",["raw","refit"])):
                for name,ids in MENUS.items():
                    if scope=="absolute" and name=="fixed_second":
                        continue
                    keys = {}
                    for w in worlds:
                        days,members,bit,neutral,paths,cost,_ = cells[w]
                        arms = np.tile(ids,(len(days),1))
                        if scope=="absolute":
                            arms ^= 2*bit[:,None]
                        keys[w] = arms
                    rr = np.arange(len(days))
                    cost = np.concatenate([cells[w][-2][rr[:,None],keys[w]].reshape(len(rr),len(ids),-1) for w in worlds],axis=2)
                    penalty = np.zeros(cost.shape[:2],bool)
                    pick,_ = reached.options.first.prefix.omissions.solve(cost,penalty)
                    possible = pick is not None
                    assert possible==(substitute(cost,penalty) is not None)
                    tag = dict(seed=seed,stage=stage,scope=scope,menu=name)
                    results.append(tag|dict(possible=possible))
                    if name=="fixed_second":
                        assert possible==prior.loc[(seed,stage,scope),"possible"]
                    if not possible:
                        continue
                    for w in worlds:
                        day,member,bit,off,paths,_,_ = cells[w]
                        take = keys[w][rr,pick]
                        for d,m,b,a in zip(day,member,bit,take):
                            witnesses.append(tag|dict(world=w,day=d,member=m,flip=int(a//2),high=int(b^(a//2)),correct=int(a%2)))
                        for end in ENDS:
                            base = policy.first.costs(off,end).mean(axis=0)
                            delta = policy.first.costs(paths[take,rr],end).mean(axis=0)-base
                            saving = -100*delta[0]/base[0]
                            assert saving>=.5-1e-8 and (delta[1:]<=policy.LIMIT[1:]+1e-8).all()
                            metrics.append(tag|dict(world=w,end=end,saving=saving)|dict(zip(FIELDS,delta)))
    table = pd.DataFrame(results)
    p = table.pivot(index=["seed","stage","menu"],columns="scope",values="possible")
    p["free"] = p.raw & p.refit
    assert (p.paired<=p.free).all()
    summary = p[["free","paired","absolute"]].stack().rename("possible").reset_index().pivot(
        index=["seed","menu","scope"],columns="stage",values="possible").astype(bool)
    summary["both"] = summary.all(axis=1)
    print(summary.groupby(["menu","scope"]).sum(),flush=True)
    for name,rows in (("bounds",results),("by_seed",summary.reset_index()),("minima",minima),
                      ("metrics",metrics),("choices",witnesses)):
        pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(Path(sys.argv[1]))
