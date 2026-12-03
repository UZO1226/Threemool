"""Minimize abandoned individual opportunities while keeping period-level water and air limits."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e510"))
import edit

info = edit.info
LIMIT = info.LIMIT


def load(root, seed, stage, world):
    case = info.read(root, seed, stage, world, masks=np.arange(16))
    day, member, code = case[:3]
    rows = np.arange(len(day))
    with np.load(root/"e500_replan_after_first_delivery"/f"s{seed}"/f"{stage}_{world}_observed.npz") as f:
        p = f["mask"]
        for key, value in (("day",day),("member",member),("trace",case[5][p,rows])):
            np.testing.assert_array_equal(f[key],value)
    table = edit.tables(p)["two"]
    table[code==0] = p[code==0,None]
    passes = np.ones((len(day),16),bool)
    for end in (95,120):
        base = info.assign.raw.measures(case[6][:,:end])
        delta = info.assign.raw.measures(case[5][:,:,:end])-base
        delta[...,0] *= 100/base[:,0]
        passes &= (delta<=LIMIT+1e-9).all(-1).T
    valid = np.zeros_like(passes)
    valid[rows[:,None],table] = True
    good = valid & passes & (code>0)[:,None]
    any_good = good.any(1)
    # For each row, all masks sharing the same prefix have the same early label.
    early_loss = np.empty_like(good)
    for prefix in range(4):
        ix = np.arange(16)%4==prefix
        early_loss[:,ix] = (any_good & ~good[:,ix].any(1))[:,None]
    late_loss = any_good[:,None] & ~good
    assert (~early_loss | late_loss).all()
    return case, table, good, np.stack((early_loss,late_loss),axis=-1)


def options(records):
    n = len(records[0][0][0])
    rows, directives = [], []
    for r in range(n):
        common = np.stack([data[1][r] for data in records],axis=1)
        _, ix = np.unique(common,axis=0,return_index=True)
        rows.extend([r]*len(ix))
        directives.extend(sorted(ix))
    row, directive = np.array(rows), np.array(directives)
    masks = [v[1][row,directive] for v in records]
    effect = np.concatenate([v[0][4][row,m] for v,m in zip(records,masks)],axis=1)
    loss = np.sum([v[3][row,m] for v,m in zip(records,masks)],axis=0,dtype=int)
    return row, directive, masks, effect, loss


def restrictions(day, row, effect):
    n = len(row)
    membership = csr_matrix(np.arange(len(day))[:,None] == row)
    period = [LinearConstraint(membership,1,1),LinearConstraint(
        csr_matrix(effect.reshape(n,-1).T),-np.inf,np.tile(LIMIT,effect.shape[1]))]
    dates = np.unique(day)
    water = effect[...,1:].reshape(n,-1).T*len(dates)
    daily = [LinearConstraint(csr_matrix(water*(day[row]==d)),-np.inf,np.tile(LIMIT[1:],effect.shape[1]))
             for d in dates]
    return period, daily


def solve(row, objective, constraints):
    result = milp(objective.astype(float),integrality=np.ones(len(row)),bounds=Bounds(0,1),
                  constraints=constraints,options={"mip_rel_gap":0.})
    if result.status == 2:
        return None
    assert result.success,result.message
    selected = np.flatnonzero(np.rint(result.x))
    np.testing.assert_array_equal(row[selected], np.arange(row.max()+1))
    total = int(objective[selected].sum())
    np.testing.assert_allclose([result.mip_dual_bound,result.fun],[total,total],rtol=0,atol=1e-7)
    return selected


def audit(case, masks, good, table, each_day):
    days, _, codes = case[:3]
    rows = np.arange(len(days))
    trace = case[5][masks,rows]
    hit = np.ones(len(rows),bool)
    for ei,end in enumerate((95,120)):
        actual, base = [info.assign.raw.measures(v[:,:end]) for v in (trace,case[6])]
        delta = actual-base
        avg = delta.mean(0)
        avg[0] *= 100/base[:,0].mean()
        np.testing.assert_allclose(avg,case[4][rows,masks,ei].sum(0),rtol=0,atol=1e-8)
        assert (avg<=LIMIT+1e-8).all()
        if each_day:
            for d in np.unique(days):
                assert (delta[days==d,1:].mean(0)<=LIMIT[1:]+1e-8).all()
        delta[:,0] *= 100/base[:,0]
        hit &= (delta<=LIMIT+1e-9).all(1)
    np.testing.assert_array_equal(hit & (codes>0),good[rows,masks])
    abandoned = np.zeros((len(rows),2),int)
    for r,m in enumerate(masks):
        feasible = set(int(k) for k in table[r] if good[r,k])
        abandoned[r] = (bool(feasible) and not any(k%4==m%4 for k in feasible),
                        bool(feasible) and m not in feasible)
    return abandoned


def run(root, seed, stage):
    worlds = {w: load(root,seed,stage,w) for w in edit.WORLDS}
    c = worlds[edit.WORLDS[0]][0]
    day,member = c[:2]
    for other in worlds.values():
        for a,b in zip(c[:3],other[0][:3]):
            np.testing.assert_array_equal(a,b)
    reference = pd.read_csv(HERE.parent/"e510"/"bounds.csv").query(
        "seed==@seed and stage==@stage and mode=='two'").set_index("scope")
    bounds, witness = [], []
    for scope in (*edit.WORLDS,"paired"):
        units = edit.WORLDS if scope == "paired" else (scope,)
        records = [worlds[w] for w in units]
        row, directive, masks, effect, loss = options(records)
        con, extra = restrictions(day,row,effect)
        free = np.array([loss[row==r].min(0) for r in range(len(day))]).sum(0)
        opportunities = sum(int(data[2].any(1).sum()) for data in records)
        one_direction = sum(int(np.logical_xor(*[np.any(
            data[2][:,((np.arange(16)>>1)&1)==h],axis=1) for h in (0,1)]).sum()) for data in records)
        if len(units)==1:
            np.testing.assert_array_equal(free,0)
        previous = free
        for daily in (False,True):
            values = []
            for j,kind in enumerate(("early","final")):
                selection = solve(row,loss[:,j],con+extra if daily else con)
                exists = selection is not None
                assert exists == bool(reference.loc[scope,"all_dates" if daily else "period"])
                tag = dict(seed=seed,stage=stage,scope=scope,all_dates=daily,objective=kind)
                total = int(loss[selection,j].sum()) if exists else None
                bounds.append(dict(**tag,opportunities=opportunities,one_direction=one_direction,
                                   free_minimum=free[j],feasible=exists,minimum=total,
                                   additional=total-free[j] if exists else None))
                values.append(total if exists else np.inf)
                if not exists:
                    continue
                verified = 0
                for world,data,picks in zip(units,records,masks):
                    m = picks[selection]
                    missed = audit(data[0],m,data[2],data[1],daily)
                    verified += missed[:,j].sum()
                    for r in range(len(day)):
                        witness.append(dict(**tag,world=world,day=day[r],member=member[r],mask=m[r],
                                            directive=directive[selection[r]],early_miss=missed[r,0],final_miss=missed[r,1]))
                assert verified == total
            assert values[0]<=values[1] and (np.array(values)>=previous).all()
            previous = np.array(values)
    print(seed,stage,[(r["objective"],r["all_dates"],r["minimum"]) for r in bounds if r["scope"]=="paired"],flush=True)
    return bounds,witness


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    all_bounds, all_witness = [], []
    for seed in ([12] if a.pilot else range(10,15)):
        for stage in (("check",) if a.pilot else ("fit","check")):
            b,w=run(a.root,seed,stage)
            all_bounds.extend(b)
            all_witness.extend(w)
    if not a.pilot:
        pd.DataFrame(all_bounds).to_csv(HERE/"bounds.csv",index=False)
        pd.DataFrame(all_witness).to_csv(HERE/"witness.csv",index=False)
