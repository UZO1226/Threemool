"""Maximize worst-horizon savings over two measured first actions with the deployed continuation."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e510"))
import edit

PROJECT = "e519_fixed_later_policy"
LIMIT = edit.info.LIMIT
MODES = ("absolute","relative","independent","allow_gap")


def read(root, seed, stage, world):
    folder = f"s{seed}"
    src = root/PROJECT/folder
    case = edit.info.read(root,seed,stage,world,masks=np.arange(16))
    day,member,code = case[:3]
    rows = np.arange(len(day))
    active = rows[code>0]
    name = f"{stage}_{world}"
    logs = pd.read_csv(src/"decisions.csv").query("stage==@stage and world==@world")
    choices = []
    for h,method in enumerate(("low","high")):
        with np.load(src/f"{name}_{method}.npz") as f:
            m = f["mask"]
            np.testing.assert_array_equal(f["trace"],case[5][m,rows])
            for key,value in (("day",day),("member",member)):
                np.testing.assert_array_equal(f[key],value)
        d = logs[logs.method==method].set_index(["day","member"]).loc[list(zip(day[active],member[active]))]
        if h==0:
            parent = m.copy()
            parent[active] = d.parent
            eligible = np.zeros(len(day),bool)
            eligible[active] = d.neighbors.to_numpy()>0
        np.testing.assert_array_equal(d.parent,parent[active])
        np.testing.assert_array_equal(d.neighbors.to_numpy()>0,eligible[active])
        np.testing.assert_array_equal(m[active],d.chosen)
        np.testing.assert_array_equal((m[eligible]>>1)&1,h)
        np.testing.assert_array_equal(m[~eligible],parent[~eligible])
        choices.append(m)
    choices = np.stack(choices)
    with np.load(root/"e500_replan_after_first_delivery"/folder/f"{name}_observed.npz") as f:
        np.testing.assert_array_equal(parent,f["mask"])
    for project,method in (("e513_two_stage_delivery","water"),("e516_feasible_continuations","flex")):
        with np.load(root/project/folder/f"{name}_{method}.npz") as f:
            bits = (f["mask"]>>1)&1
            selected = choices[bits,rows]
            np.testing.assert_array_equal(selected,f["mask"])
            np.testing.assert_array_equal(case[5][selected,rows],f["trace"])
    relaxed = choices.copy()
    gap = (code>0) & ~eligible
    for h in (0,1):
        relaxed[h,gap] = (parent[gap] & ~2) | (2*h)
        assert (edit.COUNTS[relaxed[h]^parent]<=2).all() and (edit.COUNTS[relaxed[h]]<=3).all()
    low,high = case[5][choices,rows]
    step = np.where(code>0,15+6*((code-1)//3),120)
    locked = np.arange(120)<step[:,None]
    np.testing.assert_array_equal(low[locked],high[locked])
    np.testing.assert_array_equal(low[~eligible],high[~eligible])
    different_flow = low[active,step[active],0]!=high[active,step[active],0]
    stats = dict(seed=seed,stage=stage,world=world,active=len(active),eligible=int(eligible.sum()),
                 different_second_flow=int(different_flow.sum()),
                 different_path=int((low!=high).any(axis=(1,2)).sum()))
    return case,choices,relaxed,bits,stats


def menu(data, mode):
    day = data[0][0][0]
    rows, chosen_masks = [], []
    for r in range(len(day)):
        directions = [(0,0),(1,1)]
        if mode=="relative":
            a,b = (w[3][r] for w in data)
            directions.extend([(a,b),(1-a,1-b)])
        if mode in ("independent","allow_gap"):
            directions = list(product((0,1),repeat=2))
        source = 2 if mode=="allow_gap" else 1
        pairs = {tuple(d[source][h,r] for d,h in zip(data,hs)) for hs in directions}
        rows.extend([r]*len(pairs))
        chosen_masks.extend(sorted(pairs))
    row = np.array(rows)
    masks = np.array(chosen_masks)
    effect = np.concatenate([d[0][4][row,masks[:,i]] for i,d in enumerate(data)],axis=1)
    return row,masks,effect


def optimize(day,row,effect,daily,*,solver_options=None):
    k = len(row)
    conditions = effect.shape[1]
    def matrix(a, last):
        return csr_matrix(np.column_stack((a,np.full(len(a),last))))
    constraints = [
        LinearConstraint(matrix(np.arange(len(day))[:,None]==row,0),1,1),
        LinearConstraint(matrix(effect[...,0].T,1),-np.inf,0),
        LinearConstraint(matrix(effect[...,1:].reshape(k,-1).T,0),-np.inf,np.tile(LIMIT[1:],conditions))]
    if daily:
        dates = np.unique(day)
        water = effect[...,1:].reshape(k,-1).T*len(dates)
        for date in dates:
            constraints.append(LinearConstraint(matrix(water*(day[row]==date),0),-np.inf,np.tile(LIMIT[1:],conditions)))
    result = milp(np.r_[np.zeros(k),-1.],integrality=np.r_[np.ones(k),0],
                  bounds=Bounds(np.r_[np.zeros(k),-np.inf],np.r_[np.ones(k),np.inf]),
                  constraints=constraints,options={"mip_rel_gap":0., **(solver_options or {})})
    if result.status==2:
        return None,-np.inf
    assert result.success,result.message
    selected = np.flatnonzero(np.rint(result.x[:-1]))
    np.testing.assert_array_equal(row[selected],np.arange(len(day)))
    value = -effect[selected,:,0].sum(0).max()
    np.testing.assert_allclose([result.x[-1],-result.fun,-result.mip_dual_bound],value,rtol=0,atol=2e-7)
    return selected,float(value)



def check_optimizer():
    # One path can offset the other's water excess in the period but not on its own day.
    days=np.array([0,1])
    row=np.repeat(np.arange(2),2)
    effect=np.zeros((4,2,4))
    effect[:,:,0]=[[-1.,-.5],[-4.,-3.],[-1.,-1.],[-.5,-2.]]
    effect[:,0,1]=[0.,1.,0.,-1.]
    for daily in (False,True):
        possible=[]
        for a,b in product((0,1),(2,3)):
            sel=np.array([a,b])
            feasible=(effect[sel,:,1:].sum(0)<=LIMIT[1:]).all()
            if daily:
                feasible &= (2*effect[sel,:,1:]<=LIMIT[1:]).all()
            if feasible:
                possible.append(-effect[sel,:,0].sum(0).max())
        _,best=optimize(days,row,effect,daily)
        np.testing.assert_allclose(best,max(possible),atol=1e-10)
    effect[:,:,1]=1.
    selected,best=optimize(days,row,effect,False)
    assert selected is None and best==-np.inf

def audit(data, masks, daily):
    day = data[0][0][0]
    rows = np.arange(len(day))
    savings = []
    for wi,d in enumerate(data):
        c = d[0]
        path = c[5][masks[:,wi],rows]
        for ei,end in enumerate((95,120)):
            a,b = [edit.info.assign.raw.measures(v[:,:end]) for v in (path,c[6])]
            delta = a-b
            avg = delta.mean(0)
            avg[0] *= 100/b[:,0].mean()
            np.testing.assert_allclose(avg,c[4][rows,masks[:,wi],ei].sum(0),rtol=0,atol=1e-8)
            assert (avg[1:]<=LIMIT[1:]+1e-8).all()
            if daily:
                for date in np.unique(day):
                    assert (delta[day==date,1:].mean(0)<=LIMIT[1:]+1e-8).all()
            savings.append(-avg[0])
    return min(savings)



def water_floors(data,mode,seed,stage):
    output=[]
    for w,d in zip(edit.WORLDS,data):
        c=d[0]
        choices=d[2 if mode=="allow_gap" else 1]
        rows=np.arange(len(c[0]))
        traces=c[5][choices,rows]
        for ei,end in enumerate((95,120)):
            neutral=edit.info.assign.raw.measures(c[6][:,:end])
            delta=edit.info.assign.raw.measures(traces[:,:,:end])-neutral
            for j,metric in enumerate(("nh","do","mean_nh"),start=1):
                best=delta[:,:,j].argmin(0)
                path=traces[best,rows]
                floor=float(delta[:,:,j].min(0).mean())
                np.testing.assert_allclose((edit.info.assign.raw.measures(path[:,:end])-neutral)[:,j].mean(),
                                           floor,rtol=0,atol=1e-9)
                np.testing.assert_allclose(c[4][rows,choices[best,rows],ei,j].sum(),floor,rtol=0,atol=1e-8)
                output.append(dict(seed=seed,stage=stage,world=w,mode=mode,end=end,metric=metric,
                                   minimum=floor,limit=LIMIT[j],violates=floor>LIMIT[j]+1e-9))
    return output

def run(root,seed):
    bounds,witness,stats,floors = [],[],[],[]
    for stage in ("fit","check"):
        data = [read(root,seed,stage,w) for w in edit.WORLDS]
        stats.extend(d[-1] for d in data)
        for a,b in zip(data[0][0][:3],data[1][0][:3]):
            np.testing.assert_array_equal(a,b)
        day,member = data[0][0][:2]
        prior = [-np.inf,-np.inf]
        for mode in MODES:
            row,masks,effect = menu(data,mode)
            values=[]
            for daily in (False,True):
                ix,value = optimize(day,row,effect,daily)
                values.append(value)
                tag=dict(seed=seed,stage=stage,mode=mode,all_dates=daily)
                bounds.append(dict(**tag,water_feasible=ix is not None,
                                   saving_pct=value if ix is not None else None,half=value>=.5-1e-9))
                if ix is not None:
                    picks=masks[ix]
                    np.testing.assert_allclose(audit(data,picks,daily),value,rtol=0,atol=1e-8)
                    witness.extend(dict(**tag,day=d,member=m,raw=int(a),refit=int(b))
                                   for d,m,(a,b) in zip(day,member,picks))
            assert values[0]+1e-7>=values[1] and (np.array(values)+1e-7>=prior).all()
            if mode in ("independent","allow_gap"):
                lower=water_floors(data,mode,seed,stage)
                if any(r["violates"] for r in lower):
                    assert values[0]==-np.inf
                floors.extend(lower)
            prior=np.array(values)
        print(seed,stage,prior.tolist(),flush=True)
    out=root/PROJECT/f"s{seed}"
    for name,table in (("bounds",bounds),("witness",witness),("branches",stats),("water_floors",floors)):
        pd.DataFrame(table).to_csv(out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    check_optimizer()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","witness","branches","water_floors"):
            df=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            df.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                df.groupby(["seed","mode","all_dates","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
