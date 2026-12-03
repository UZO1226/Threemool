"""Test observation-sharing constraints for each stage of the aeration policy."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e645 import response

policy = response.policy
MODES = ("free","early","late","both","memory")


def groups(obs,mode):
    x,y = (np.asarray(v,int) @ [4,2,1] for v in obs)
    first = x if mode in ("early","both","memory") else None
    second = None
    if mode in ("late","both","memory"):
        second = 8*np.arange(3)[None,:]+y
        if mode=="memory":
            second = 24*x[:,None]+second
    return first,second


def consistent(labels, decisions):
    if labels is None:
        return True
    return all(np.unique(decisions[labels==v]).size==1 for v in np.unique(labels))


def check_route(arms, first, second):
    parent,bit = np.divmod(arms,2)
    reached = None if second is None else second[np.arange(len(arms)),parent]
    return consistent(first,parent) and consistent(reached,bit)


def solve(delta,first,second,limits):
    n = len(delta)
    rr = np.arange(n)
    arm = np.arange(6*n).reshape(n,3,2)
    size = arm.size
    cols, values, lines, lower, upper = [], [], [], [], []

    def constraint(ids, coefficients, lo, hi):
        ids = np.asarray(ids).ravel()
        lines.extend([len(lower)]*len(ids))
        cols.extend(ids)
        values.extend(coefficients)
        lower.append(lo)
        upper.append(hi)

    for paths in arm:
        constraint(paths,np.ones(6),1,1)
    if first is not None:
        _,labels = np.unique(first,return_inverse=True)
        for g in np.unique(labels):
            table = np.arange(size,size+3)
            size += 3
            constraint(table,[1,1,1],1,1)
            for i in rr[labels==g]:
                for j in range(3):
                    constraint([*arm[i,j],table[j]],[1,1,-1],0,0)
    if second is not None:
        for g in np.unique(second):
            decision = size
            size += 1
            for i,j in zip(*np.where(second==g)):
                lo,hi = arm[i,j]
                constraint([lo,decision],[1,1],-np.inf,1)
                constraint([hi,decision],[1,-1],-np.inf,0)
    for i in range(2):
        for j in range(4):
            constraint(arm,delta[:,:,i,j].ravel(),-np.inf,n*limits[i,j])
    matrix = coo_matrix((values,(lines,cols)),shape=(len(lower),size)).tocsc()
    result = milp(np.zeros(size),integrality=np.ones(size),bounds=Bounds(0,1),
                  constraints=LinearConstraint(matrix,lower,upper),
                  options={"mip_rel_gap":0,"mip_feasibility_tolerance":1e-9})
    if result.status==2:
        return None
    assert result.success,result.message
    pick = result.x[:arm.size].reshape(n,6).argmax(axis=1)
    assert check_route(pick,first,second)
    assert (delta[rr,pick].mean(axis=0)<=limits+1e-8).all()
    return pick


def small_check(obs,delta):
    # Crafted sharing conflicts are checked against all 6^3 routes.
    ids = [0,1,2]
    x,y = (v[ids].copy() for v in obs)
    x[:] = x[0]
    y[:] = y[0]
    d = delta[ids]
    routes = np.array(list(product(range(6), repeat=3)))
    metrics = np.array([d[np.arange(3),a].mean(axis=0) for a in routes])
    for mode in MODES:
        f,s = groups((x,y),mode)
        allowed = np.array([check_route(a,f,s) for a in routes])
        for limit in (metrics[13]+1e-7,metrics[100]+1e-7,metrics.min(axis=0)-1.0):
            ok = ((metrics<=limit+1e-9).all(axis=(1,2)) & allowed).any()
            assert (solve(d,f,s,limit) is not None)==ok


def run(root,pilot):
    decisions = pd.read_csv(response.HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    base = pd.read_csv(HERE.parent/"e642/bounds.csv").query("first_count==3 and tail=='free'").set_index(policy.KEY)
    simple = pd.read_csv(response.HERE/"metrics.csv").query("end==120").set_index(policy.KEY)
    limits = np.tile(policy.LIMIT,(2,1))
    records, witnesses, physical = [], [], []
    for key in sorted(decisions.groups):
        if pilot and key!=(11,"fit","refit"):
            continue
        obs,delta = response.cell(root,key,decisions)
        if pilot:
            small_check(obs,delta)
        day,members,_,off,_,tr = policy.plant.load(root,key,decisions)
        tag = dict(zip(policy.KEY,key))
        feasible = {}
        for mode in MODES:
            first,second = groups(obs,mode)
            picks = solve(delta,first,second,limits)
            possible = picks is not None
            feasible[mode] = possible
            records.append(tag|dict(mode=mode,possible=possible))
            if possible:
                stats = delta[np.arange(len(day)),picks].mean(axis=0)
                chosen = tr[picks,np.arange(len(day))]
                for j,end in enumerate(policy.first.ENDS):
                    neutral = policy.first.costs(off,end).mean(axis=0)
                    v = policy.first.costs(chosen,end).mean(axis=0)-neutral
                    saving = -100*v[0]/neutral[0]
                    np.testing.assert_allclose(stats[j],np.r_[-saving,v[1:]],atol=1e-9,rtol=0)
                    physical.append(tag|dict(mode=mode,end=end,saving=saving)|dict(zip(policy.first.FIELDS,v)))
                for d,m,a in zip(day,members,picks):
                    witnesses.append(tag|dict(mode=mode,day=d,member=m,arm=a))
        assert feasible["free"]==base.loc[key,"possible"]
        assert feasible["both"]<=feasible["memory"]<=feasible["early"]<=feasible["free"]
        assert feasible["both"]<=feasible["late"]<=feasible["free"]
        assert (simple.loc[key,"possible_rules"]>0)<=feasible["both"]
        print(key,feasible,flush=True)
    if not pilot:
        table = pd.DataFrame(records)
        seeds = table.groupby(["mode","seed","stage"]).possible.all().unstack("stage")
        seeds["joint"] = seeds.all(axis=1)
        print(seeds.groupby("mode").sum())
        for name,rows in (("bounds",records),("seeds",seeds.reset_index()),("metrics",physical),("witness",witnesses)):
            pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
