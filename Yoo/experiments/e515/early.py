"""Minimize the number of real 45-minute decisions that must be revised in hindsight."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e510"))
import edit

PROJECT = "e515_required_early_changes"
TYPES = ("parent","frozen","anticipate")


def prepare(root, seed, stage):
    src = root/"e513_two_stage_delivery"/f"s{seed}"
    log = pd.read_csv(src/"decisions.csv").set_index(["stage","world","method"]).sort_index()
    cases, plans, menus = [], [], []
    for world in edit.WORLDS:
        c = edit.info.read(root, seed, stage, world, masks=np.arange(16))
        day, member, code = c[:3]
        active = np.flatnonzero(code)
        with np.load(root/"e500_replan_after_first_delivery"/f"s{seed}"/f"{stage}_{world}_observed.npz") as f:
            p = f["mask"]
            np.testing.assert_array_equal(f["trace"], c[5][p,np.arange(len(p))])
        starts = {"parent": p}
        for method in TYPES[1:]:
            a = log.loc[stage, world, method].set_index(["day","member"]).loc[list(zip(day[active],member[active]))]
            starts[method] = p.copy()
            starts[method][active] = a.at45
            with np.load(src/f"{stage}_{world}_{method}.npz") as f:
                m = f["mask"]
                np.testing.assert_array_equal(m % 4, starts[method] % 4)
                tr = f["trace"]
                for r in active:
                    end = 16+6*((code[r]-1)//3)
                    np.testing.assert_array_equal(tr[r,:end],c[5][starts[method][r],r,:end])
        choices = edit.tables(p)["two"]
        menu = [np.unique(choices[r]) if v else p[r:r+1] for r,v in enumerate(code)]
        for start in starts.values():
            assert all(a in opts for a, opts in zip(start,menu))
        cases.append(c)
        plans.append(starts)
        menus.append(menu)
    for a,b in zip(cases[0][:3], cases[1][:3]):
        np.testing.assert_array_equal(a,b)
    return cases,plans,menus


def solve(cases, plans, menus, method, each_day, physical, *, max_changes=None, exclude=(), shared_revision=()):
    day, member, code = cases[0][:3]
    n = len(day)
    wi, row, mask = np.array([(w,r,int(m)) for w,menu in enumerate(menus)
                              for r,options in enumerate(menu) for m in options], int).T
    k = len(mask)
    # A single extra binary variable per paired member carries the union of the two changes.
    matrix, lb, ub = [], [], []
    def add(left, right, low, high):
        matrix.append(np.r_[left,right])
        lb.append(low)
        ub.append(high)
    changed = np.zeros(k, bool)
    dates = np.unique(day)
    for w,c in enumerate(cases):
        sel = wi == w
        rr, mm = row[sel], mask[sel]
        p = plans[w][method][rr]
        if physical:
            step = np.where(code[rr]>0, 15+6*((code[rr]-1)//3), 0)
            changed[sel] = c[5][mm,rr,step,0] != c[5][p,rr,step,0]
        else:
            changed[sel] = (mm & 2) != (p & 2)
        for r in range(n):
            there = sel & (row == r)
            add(there, np.zeros(n), 1, 1)
            add(there & changed,-(np.arange(n)==r).astype(float),-np.inf,0)
        effects = c[4][rr,mm]
        for ei in range(2):
            for j,cap in enumerate(edit.info.LIMIT):
                values = np.zeros(k)
                values[sel] = effects[:,ei,j]
                add(values,np.zeros(n),-np.inf,cap)
                if each_day and j:
                    for d in dates:
                        add(values*(day[row]==d)*len(dates),np.zeros(n),-np.inf,cap)
    for r in shared_revision:
        # Only rows with a different proposed command in both plants couple the two gates.
        base_bits = np.array([plan[method][r] & 2 for plan in plans])
        revision = (row == r) & ((mask & 2) != base_bits[wi])
        add(revision * np.where(wi == 0, 1., -1.), np.zeros(n), 0, 0)
    if max_changes is not None:
        add(np.zeros(k), np.ones(n), -np.inf, max_changes)
    for locations in exclude:
        assert len(locations) == max_changes
        add(np.zeros(k), np.isin(np.arange(n), locations), -np.inf, len(locations)-1)
    objective = np.r_[np.zeros(k), np.ones(n)]
    opt = milp(objective, integrality=np.ones(k+n), bounds=Bounds(0,1),
               constraints=LinearConstraint(csr_matrix(np.array(matrix)),lb,ub),options={"mip_rel_gap":0.})
    if opt.status == 2:
        return None, []
    assert opt.success and abs(opt.fun-opt.mip_dual_bound)<1e-6, opt.message
    chosen = np.flatnonzero(np.rint(opt.x[:k]))
    union = np.zeros(n,bool)
    witness = []
    for w,c in enumerate(cases):
        cols = chosen[wi[chosen]==w]
        rr, mm = row[cols], mask[cols]
        np.testing.assert_array_equal(rr,np.arange(n))
        base = plans[w][method]
        trace = c[5][mm,rr]
        step = np.where(code>0,15+6*((code-1)//3),0)
        nominal = ((mm ^ base) & 2) != 0
        delivered = trace[rr,step,0] != c[5][base,rr,step,0]
        assert (~delivered | nominal).all()
        fixed = np.arange(120) < np.where(code>0,step+1,120)[:,None]
        same_flow = fixed & ~delivered[:,None]
        np.testing.assert_array_equal(trace[same_flow],c[5][base,rr][same_flow])
        union |= delivered if physical else nominal
        for ei,end in enumerate((95,120)):
            a,b = [edit.info.assign.raw.measures(v[:,:end]) for v in (trace,c[6])]
            delta = a-b
            avg = delta.mean(0)
            avg[0] *= 100/b[:,0].mean()
            np.testing.assert_allclose(avg,c[4][rr,mm,ei].sum(0),atol=1e-8,rtol=0)
            assert (avg <= edit.info.LIMIT+1e-8).all()
            if each_day:
                for d in dates:
                    assert (delta[day==d,1:].mean(0) <= edit.info.LIMIT[1:]+1e-8).all()
        for r in rr:
            witness.append(dict(world=edit.WORLDS[w],day=day[r],member=member[r],at45=base[r],mask=mm[r],
                                command_changed=nominal[r],flow_changed=delivered[r]))
    np.testing.assert_array_equal(np.rint(opt.x[k:]),union)
    assert union.sum() == round(opt.fun)
    return int(union.sum()), witness


def run(root, seed, pilot):
    results, witnesses = [], []
    historical = pd.read_csv(HERE.parent/"e512"/"bounds.csv")
    for stage in ("fit","check"):
        cases,plans,menus = prepare(root,seed,stage)
        ref = historical.query("seed==@seed and stage==@stage and mode=='60_75' and scope in ['raw','refit']")
        assert len(ref)==2
        for daily in (False,True):
            feasible = []
            for method in TYPES:
                bounds = []
                for physical in (False,True):
                    minimum, rows = solve(cases,plans,menus,method,daily,physical)
                    tag = dict(seed=seed,stage=stage,method=method,all_dates=daily,
                               objective="flow" if physical else "command")
                    results.append(dict(**tag,feasible=minimum is not None,minimum=minimum))
                    witnesses.extend([dict(**tag,**s) for s in rows])
                    bounds.append(np.inf if minimum is None else minimum)
                assert bounds[1]<=bounds[0] and np.isfinite(bounds).all()==np.isfinite(bounds).any()
                feasible.append(np.isfinite(bounds[0]))
                if method=="parent":
                    assert (bounds[0]==0) == ref["all_dates" if daily else "period"].all()
            assert len(set(feasible))==1
        if pilot:
            print(seed,stage,"baseline, optimality, flows and water verified",flush=True)
            return
    out=root/PROJECT/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/"bounds.csv",index=False)
    pd.DataFrame(witnesses).to_csv(out/"witness.csv",index=False)
    print(seed,"both stages and objectives checked",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","witness"):
            t=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            t.to_csv(HERE/f"{name}.csv",index=False)
