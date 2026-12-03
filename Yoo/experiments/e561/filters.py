"""Minimize terminal local-rule exceptions subject to both process-wide physical constraints."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e548 import edits
from e560 import components as info

rp = info.rp
PROJECT = "e561_terminal_filter_exceptions"


def flags(truth,volume):
    # Earlier program, recipient, world, terminal instruction, horizon, metric.
    base = truth[:,:,:,:1]
    water = (truth[...,1:]<=np.maximum(base[...,1:],info.pair.WATER)+1e-9).all(axis=(2,4,5))
    air = np.round(100*(truth-base)[...,0]/volume[None,:,:,None,:],10)
    strict = (air<0).all(axis=(2,4))
    weak = (air<=0).all(axis=(2,4))
    strict[:,:,0] = True
    weak[:,:,0] = True
    return {"free":np.ones_like(water),"water":water,"strict_air":strict,"weak_air":weak,
            "water_strict":water&strict,"water_weak":water&weak}


class Allocation(edits.Allocation):
    def __init__(self,cases,routes,filters):
        self.cases = cases
        self.n = len(cases[0][0])
        choices = []
        for r in range(self.n):
            seen = set()
            for p,f in np.ndindex(routes.shape[1],3):
                code = tuple(routes[:,p,r,f])
                allowed = tuple(mask[p,r,f] for mask in filters.values())
                if (code,allowed) not in seen:
                    seen.add((code,allowed))
                    choices.append((r,p,f,code,allowed))
        self.row,self.prefix,self.final,self.route,allowed = map(np.array,zip(*choices))
        self.bad = {name:~allowed[:,i] for i,name in enumerate(filters)}
        costs = np.concatenate([c[4][self.row,self.route[:,w]] for w,c in enumerate(cases)],axis=1)
        limit = np.tile([-.5,0.,0.,.05],costs.shape[1])
        self.constraints = [LinearConstraint(csr_matrix(np.arange(self.n)[:,None]==self.row),1.,1.),
                            LinearConstraint(csr_matrix(costs.reshape(len(costs),-1).T),-np.inf,limit)]


def run(root,seed):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    records,witness = [],[]
    ref = pd.read_csv(info.HERE/"bounds.csv").query("seed==@seed and method=='free' and scope=='shared'").set_index("stage")
    for stage in ("fit","check"):
        cases = [rp.available.add_direction(root,study,seed,stage,w)[0] for w in rp.WORLDS]
        with np.load(root/info.PROJECT/f"s{seed}"/f"{stage}.npz") as f:
            routes = f["routes"][:,:9]
            truth = f["truth"][:9]
            for c in cases:
                np.testing.assert_array_equal(c[0],f["day"])
                np.testing.assert_array_equal(c[1],f["member"])
        rows = np.arange(len(cases[0][0]))
        volumes = []
        for w,c in enumerate(cases):
            d = rp.summarize(*c[:3],c[5],c[6])
            np.testing.assert_allclose(d.delta[routes[w],rows[None,:,None]],truth[:,:,w],rtol=0,atol=1e-8)
            volumes.append(d.neutral[:,:,0])
        masks = flags(truth,np.stack(volumes,axis=1))
        problem = Allocation(cases,routes,masks)
        counts = {}
        for name,mask in masks.items():
            arms = np.where(mask[None],routes,routes[:,:,:,:1]).transpose(0,1,3,2).reshape(2,27,len(rows))
            v,_ = rp.first.space.selection.evaluate(cases,arms,range(27),True)
            k,pick = problem.solve(problem.bad[name])
            assert (k==0)==(v>=.5-1e-8)
            assert (k is not None)==ref.loc[stage,"half"]
            if name=="free":
                assert np.isfinite(v)==ref.loc[stage,"water"]
                if np.isfinite(v):
                    np.testing.assert_allclose(v,ref.loc[stage,"saving"],rtol=0,atol=2e-7)
            counts[name] = np.inf if k is None else k
            records.append(dict(seed=seed,stage=stage,rule=name,water=np.isfinite(v),saving=v if np.isfinite(v) else np.nan,
                                half=v>=.5-1e-8,minimum=k))
            if pick is None:
                continue
            for i in pick[problem.bad[name][pick]]:
                r,p,f = problem.row[i],problem.prefix[i],problem.final[i]
                delta = truth[p,r,:,f]-truth[p,r,:,0]
                witness.append(dict(seed=seed,stage=stage,rule=name,day=cases[0][0][r],member=cases[0][1][r],
                                    prefix=p,flag=f,water_pass=masks["water"][p,r,f],weak_air=masks["weak_air"][p,r,f],
                                    strict_air=masks["strict_air"][p,r,f],largest_air_increase=delta[...,0].max(),
                                    smallest_air_increase=delta[...,0].min()))
        assert counts["water_strict"]>=counts["water_weak"]>=max(counts["water"],counts["weak_air"])
        assert counts["water_strict"]>=counts["strict_air"]>=counts["weak_air"]
        print(seed,stage,"all filter allocations and minimum exceptions verified",flush=True)
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(dest/"bounds.csv",index=False)
    cols = ["seed","stage","rule","day","member","prefix","flag","water_pass","weak_air","strict_air","largest_air_increase","smallest_air_increase"]
    pd.DataFrame(witness,columns=cols).to_csv(dest/"witness.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","witness"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
