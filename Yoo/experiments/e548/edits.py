"""Minimize first physical changes and test whether individual changes are necessary."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e544 import available

first = available.first
PROJECT = "e548_minimum_first_changes"
METHODS = ("original","same","cross")


def labels(root,seed,stage,world,case,method):
    if method=="original":
        source = pd.read_csv(root/"e545_guarded_replanning"/f"s{seed}"/"decisions.csv")
    else:
        source = pd.read_csv(root/"e547_split_suffix_scores"/f"s{seed}"/"decisions.csv").query("method==@method")
    source = source.query("stage==@stage and world==@world").set_index(["day","member"])
    keys = list(zip(case[0],case[1]))
    assert source.index.is_unique and set(source.index)<=set(keys)
    return source.plan.reindex(keys,fill_value=0).to_numpy(int)//9


class Allocation:
    def __init__(self,cases,menus,original):
        self.cases = cases
        self.n = len(cases[0][0])
        rr = np.arange(self.n)
        step = np.where(cases[0][2],15+6*((cases[0][2]-1)//3),0)
        self.base = np.stack([c[5][m[9*a,rr],rr,step,0] for c,m,a in zip(cases,menus,original)],axis=1)
        pairs,arms,flags,recipients,physical,nominal = [],[],[],[],[],[]
        for r in rr:
            # Equivalent route pairs with the same edit costs have the same feasible continuations.
            known = set()
            for arm in (-1,0,1,2,3):
                a = original[:,r] if arm==-1 else np.full(2,arm)
                change = bool(np.any(a!=original[:,r]))
                for suffix in range(9):
                    routes = tuple(int(m[9*b+suffix,r]) for m,b in zip(menus,a))
                    identity = routes,change
                    if identity in known:
                        continue
                    known.add(identity)
                    supplied = [c[5][j,r,step[r],0] for c,j in zip(cases,routes)]
                    physical.append(np.any(supplied!=self.base[r]))
                    nominal.append(change)
                    recipients.append(r)
                    arms.append(arm)
                    flags.append(suffix)
                    pairs.append(routes)
        self.row,self.route,self.arm,self.flag = map(np.array,(recipients,pairs,arms,flags))
        self.physical,self.nominal = map(np.array,(physical,nominal))
        assert np.all(~self.physical|self.nominal)
        cost = np.concatenate([c[4][self.row,self.route[:,w]] for w,c in enumerate(cases)],axis=1)
        limit = np.tile([-.5,0.,0.,.05],cost.shape[1])
        self.constraints = [LinearConstraint(csr_matrix(rr[:,None]==self.row),1,1),
                            LinearConstraint(csr_matrix(cost.reshape(len(cost),-1).T),-np.inf,limit)]
        self.step = step

    def solve(self,penalty,forbid=None,cap=None,require=None):
        n = len(self.row)
        ub = np.ones(n)
        if forbid is not None:
            ub[(self.row==forbid)&penalty] = 0.
        if require is not None:
            ub[(self.row==require)&~penalty] = 0.
        constraints = self.constraints.copy()
        if cap is not None:
            constraints.append(LinearConstraint(penalty.astype(float)[None,:],-np.inf,cap))
        res = milp(penalty.astype(float),integrality=np.ones(n),bounds=Bounds(0.,ub),
                   constraints=constraints,options={"mip_rel_gap":0.,**first.space.selection.schedule.OPTIONS})
        if res.status==2:
            return None,None
        assert res.success,res.message
        pick = np.flatnonzero(np.rint(res.x))
        np.testing.assert_array_equal(self.row[pick],np.arange(self.n))
        k = int(penalty[pick].sum())
        np.testing.assert_allclose([res.fun,res.mip_dual_bound],k,rtol=0,atol=1e-7)
        saving = first.bound.audit([(c,) for c in self.cases],self.route[pick],False)
        assert saving>=.5-1e-8
        return k,pick


def analyze(problem,key):
    results,reports,witness = [],[],[]
    for kind,penalty in (("physical",problem.physical),("nominal",problem.nominal)):
        k,pick = problem.solve(penalty)
        info = dict(**key,kind=kind,feasible=k is not None,minimum=k)
        results.append(info)
        if pick is None:
            continue
        changed = np.flatnonzero(penalty[pick])
        required_min = required_all = 0
        for r in changed:
            alternate,_ = problem.solve(penalty,forbid=r)
            assert alternate is None or alternate>=k
            required_min += alternate is None or alternate>k
            required_all += alternate is None
            reports.append(dict(**key,kind=kind,day=problem.cases[0][0][r],member=problem.cases[0][1][r],
                                minimum_if_kept=alternate,mandatory_min=alternate is None or alternate>k,
                                mandatory_all=alternate is None))
        info.update(mandatory_min=required_min,mandatory_all=required_all)
        for r,i in enumerate(pick):
            change = []
            for w,c in enumerate(problem.cases):
                delivered = c[5][problem.route[i,w],r,problem.step[r],0]
                change.append(delivered-problem.base[r,w])
            witness.append(dict(**key,kind=kind,day=problem.cases[0][0][r],member=problem.cases[0][1][r],
                                first=problem.arm[i],suffix=problem.flag[i],raw=problem.route[i,0],refit=problem.route[i,1],
                                raw_change=change[0],refit_change=change[1],changed=penalty[i]))
        assert required_all<=required_min<=k
    assert results[0]["feasible"]==results[1]["feasible"]
    if results[0]["feasible"]:
        assert results[0]["minimum"]<=results[1]["minimum"]
    return results,reports,witness


def run(root,seed):
    study = first.pi.HistoricalStudy(seed,root/first.PROJECT)
    tables = [[],[],[]]
    reference = pd.read_csv(HERE.parent/"e544"/"bounds.csv").query("seed==@seed and shared and mode=='added'").set_index("stage")
    for stage in ("fit","check"):
        cells = [available.add_direction(root,study,seed,stage,w) for w in first.bound.edit.WORLDS]
        cases,menus,_ = zip(*cells)
        for a,b in zip(cases[0][:3],cases[1][:3]):
            np.testing.assert_array_equal(a,b)
        for method in METHODS:
            original = np.stack([labels(root,seed,stage,w,c,method) for w,c in zip(first.bound.edit.WORLDS,cases)])
            problem = Allocation(cases,menus,original)
            output = analyze(problem,dict(seed=seed,stage=stage,method=method))
            assert output[0][0]["feasible"]==reference.loc[stage,"half"]
            for dst,items in zip(tables,output):
                dst.extend(items)
        print(seed,stage,"minimum counts, exclusions and trajectory integrals verified",flush=True)
    dst = root/PROJECT/f"s{seed}"
    dst.mkdir(parents=True,exist_ok=True)
    for name,data in zip(("minimum","necessity","witness"),tables):
        pd.DataFrame(data,columns=list(data[0]) if data and name!="minimum" else None).to_csv(dst/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is None:
        for name in ("minimum","necessity","witness"):
            parts=[]
            for seed in range(10,15):
                f=a.root/PROJECT/f"s{seed}"/f"{name}.csv"
                if f.stat().st_size>1:
                    parts.append(pd.read_csv(f))
            pd.concat(parts).to_csv(HERE/f"{name}.csv",index=False)
    else:
        run(a.root,a.seed)
