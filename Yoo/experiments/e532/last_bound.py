"""Optimize last-command allocation at fixed physical dose counts, then release the counts."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e519 import bound
from e531 import allocation as alloc

PROJECT = "e532_last_count_bound"
BITS = np.array(list(product((False,True), repeat=5)))
SOLVER = {"mip_feasibility_tolerance":1e-9, "primal_feasibility_tolerance":1e-9,
          "mip_abs_gap":0., "presolve":False}


def options(state, r, flags, counts):
    plan, allowed, sign, switched = state
    valid=(~flags | allowed[r]).all(1)
    if counts:
        for direction in (-1,1):
            valid &= (flags & (sign[r]==direction)).sum(1) == (switched[r] & (sign[r]==direction)).sum()
    return np.where(flags, plan[r]^8, plan[r]),valid


def solve(cases, menus, rows):
    # Each option contains a whole date, retaining all five correlated plant members.
    effects=[]
    for ids, choices in zip(rows,menus):
        effects.append(np.concatenate([case[4][ids,choices[:,w]].sum(1) for w,case in enumerate(cases)],axis=1))
    row=np.repeat(np.arange(len(rows)),[len(v) for v in menus])
    chosen, value=bound.optimize(np.arange(len(rows)),row,np.concatenate(effects),False,solver_options=SOLVER)
    if chosen is None:
        return value,None
    assignment=np.zeros((len(cases[0][0]),len(cases)),int)
    for ids, m in zip(rows,np.concatenate(menus)[chosen]):
        assignment[ids]=m.T
    audited=bound.audit([(c,) for c in cases],assignment,False)
    np.testing.assert_allclose(audited,value,atol=2e-7,rtol=0)
    return value,assignment


def run(root,seed):
    folder=f"s{seed}"
    src=root/"e530_observed_last_command"/folder
    log=pd.read_csv(src/"decisions.csv")
    reference=pd.read_csv(HERE.parent/"e531"/"metrics.csv").query("seed==@seed and control=='matched'")
    sizes=pd.read_csv(HERE.parent/"e531"/"allocations.csv").query("seed==@seed").set_index(["stage","method","day"])
    upper=pd.read_csv(HERE.parent/"e529"/"bounds.csv").query("seed==@seed and gate=='actual' and mode=='at75'")
    results,witness=[],[]
    for stage in ("fit","check"):
        cases=[alloc.info.read(root,seed,stage,w,masks=np.arange(16)) for w in bound.edit.WORLDS]
        day,member=cases[0][:2]
        dates=np.unique(day)
        rows=[np.flatnonzero(day==d) for d in dates]
        for method in ("water","one","both"):
            states=[alloc.prepare(root,folder,stage,w,method,log,c) for w,c in zip(bound.edit.WORLDS,cases)]
            shared=[]
            separate={mode:[[],[]] for mode in ("counts","free")}
            mean=np.zeros((2,2,4))
            for d,r in zip(dates,rows):
                joint=[options(s,r,s[3][r][alloc.PERMS],True) for s in states]
                keep=joint[0][1] & joint[1][1]
                pairs=np.unique(np.stack([p[keep] for p,_ in joint],axis=1),axis=0)
                assert len(pairs)==sizes.loc[stage,method,d].distinct
                shared.append(pairs)
                for w,(c,s) in enumerate(zip(cases,states)):
                    mean[w]+=c[4][r,pairs[:,w]].sum(1).mean(0)
                    for mode in separate:
                        masks,valid=options(s,r,BITS,mode=="counts")
                        opts=masks[valid]
                        assert set(map(tuple,pairs[:,w])) <= set(map(tuple,opts))
                        separate[mode][w].append(opts[:,None])
            for w,world in enumerate(bound.edit.WORLDS):
                ref=reference.query("stage==@stage and method==@method and world==@world").sort_values("end")
                expected=ref[["saving_pct","nh","do","mean_nh"]].to_numpy().copy()
                expected[:,0]*=-1
                np.testing.assert_allclose(mean[w],expected,rtol=0,atol=1e-8)
            scores={}
            for mode in ("shared","counts","free"):
                if mode=="shared":
                    value,assignment=solve(cases,shared,rows)
                else:
                    local=[solve([c],separate[mode][w],rows) for w,c in enumerate(cases)]
                    value=min(v for v,_ in local)
                    assignment=np.column_stack([a[:,0] for _,a in local]) if np.isfinite(value) else None
                if assignment is not None:
                    witness.extend(dict(seed=seed,stage=stage,method=method,mode=mode,day=d,member=j,
                                        raw=a,refit=b) for d,j,(a,b) in zip(day,member,assignment))
                scores[mode]=value
                results.append(dict(seed=seed,stage=stage,method=method,mode=mode,
                                    water=np.isfinite(value),saving=value if np.isfinite(value) else np.nan,
                                    half=value>=.5-1e-8))
            assert scores["shared"]<=scores["counts"]+2e-7 and scores["counts"]<=scores["free"]+2e-7
            if method=="water":
                orig=upper.query("stage==@stage")
                assert orig.water.all()==np.isfinite(scores["free"])
                if orig.water.all():
                    np.testing.assert_allclose(scores["free"],orig.saving.min(),rtol=0,atol=2e-7)
    out=root/PROJECT/folder
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/"bounds.csv",index=False)
    columns = ["seed", "stage", "method", "mode", "day", "member", "raw", "refit"]
    pd.DataFrame(witness, columns=columns).to_csv(out/"witness.csv",index=False)
    print(seed,"count bounds, matched mean and physical optima verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    bound.check_optimizer()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","witness"):
            df=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            df.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                df.pivot(index=["seed","method","mode"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
