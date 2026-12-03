"""Bound selection of a weekly sensor policy using only the first observation."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, kron

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e673"))
from week_mix import load,policy,ENDS,FIELDS
from episode_history import label


def levels(b,cuts,menu):
    first = menu//4
    votes = np.stack([(first==v).sum(axis=1) for v in range(3)],axis=1)
    ballots = 2*votes.argmax(axis=1)+(votes.max(axis=1)==24)
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded' and minute==45").groupby("cutoff")
    sensor = np.zeros(len(menu),int)
    for cut,idx in b.frame.groupby(cuts).indices.items():
        if cut in centers.groups:
            sensor[idx] = label(b.obs[idx],centers.get_group(cut))
    cols = pd.DataFrame({"cut":cuts,"vote":ballots,"cluster":sensor})
    for j,col in enumerate(b.obs.T):
        cols[f"x{j}"] = col
    obs = [f"x{j}" for j in range(5)]
    return cols, {name:cols.groupby(keys,sort=True).ngroup().to_numpy() for name,keys in
                  (("vote",["cut","vote"]),("combined",["cut","vote","cluster"]),("exact",["cut"]+obs))}


def exact_witness(b,menu,state):
    saved = pd.read_csv(HERE.parent/"e673/path_witness.csv").query("seed!=11").set_index(policy.KEY+policy.ID)
    r = np.flatnonzero(b.frame.seed!=11)
    baseline = saved.loc[pd.MultiIndex.from_frame(b.frame.iloc[r][policy.KEY+policy.ID]),"arm"].to_numpy()
    allowed = menu[r]==baseline[:,None]
    inactive = ~b.frame.active.to_numpy()[r]
    assert np.all(b.delta[r[inactive]]==b.delta[r[inactive],:1])
    allowed[inactive] = True
    report = []
    for cell,g in pd.Series(state[r]).groupby(state[r]).indices.items():
        common = np.flatnonzero(allowed[g].all(axis=0))
        report.append(dict(cell=cell,n=len(g),active=int((~inactive[g]).sum()),compatible=len(common),
                           expert=common[0] if len(common) else -1))
    return pd.DataFrame(report)


def design(b,menu,state,rows):
    unique,ids = np.unique(state[rows],return_inverse=True)
    index,blocks = [],[]
    for key,ix in b.frame.iloc[rows].groupby(policy.KEY).indices.items():
        r = rows[ix]
        cost = b.delta[r[:,None],menu[r]].copy()/len(r)
        cost[...,0] *= 100/b.base[r,:,0].mean(axis=0)
        totals = np.zeros((len(unique),24,2,4))
        np.add.at(totals,ids[ix],cost)
        index.extend((*key,end,field) for end in ENDS for field in FIELDS)
        blocks.append(totals.reshape(len(unique),24,8))
    return unique,pd.DataFrame(index,columns=policy.KEY+["end","field"]),np.concatenate(blocks,axis=-1)


def optimize(cost):
    n,k,h = cost.shape
    scale = np.tile(policy.SCALE,h//4)
    limit = np.tile(policy.LIMIT,h//4)/scale
    norm = cost/scale
    inequalities = hstack([csr_matrix(norm.reshape(n*k,h).T),-np.ones((h,1))],format="csr")
    eq = hstack([kron(eye(n),np.ones((1,k))),csr_matrix((n,1))],format="csr")
    res = linprog(np.r_[np.zeros(n*k),1],A_ub=inequalities,b_ub=limit,A_eq=eq,b_eq=np.ones(n),
                  bounds=[(0,None)]*(n*k)+[(None,None)],method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    assert res.success,res.message
    p = res.x[:-1].reshape(n,k)
    q = -res.ineqlin.marginals
    value = np.einsum("ij,ijh->h",p,cost)
    hi = (value/scale-limit).max()
    lo = np.einsum("ijh,h->ij",norm,q).min(axis=1).sum()-limit@q
    np.testing.assert_allclose([hi,lo],res.fun,atol=1e-7,rtol=0)
    np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-8)
    assert min(q.min(),p.min())>=-1e-8 and abs(q.sum()-1)<1e-8 and (hi<=1e-8 or lo>1e-8)
    return p,q,value,hi,lo


def run(root,pilot):
    b,cuts,menu = load(root)
    cols,states = levels(b,cuts,menu)
    exact = exact_witness(b,menu,states["exact"])
    matched = exact.compatible.min()>0
    print("Exact four-seed witness:",matched,"conflicting cells:",sum(exact.compatible==0),flush=True)
    seeds = (11,) if pilot else tuple(range(10,15))
    bounds,weights,certs = [],[],[]
    for name,state in states.items():
        if name=="exact" and (matched or pilot):
            continue
        for stage in ("fit","check"):
            allrows = np.flatnonzero((b.frame.stage==stage)&b.frame.seed.isin(seeds))
            cells,index,block = design(b,menu,state,allrows)
            subsets = [s for n in range(1,len(seeds)+1) for s in combinations(seeds,n)]
            if name=="exact":
                subsets = [s for s in subsets if len(s)==4]
            for s in subsets:
                mask = index.seed.isin(s)
                p,q,e,hi,lo = optimize(block[:,:,mask])
                tag = dict(method=name,stage=stage,seeds="|".join(map(str,s)),size=len(s))
                bounds.append(tag|dict(hi=hi,lo=lo,feasible=hi<=1e-8))
                i,j = np.where(p>0)
                weights.append(pd.DataFrame(dict(cell=cells[i],expert=j,prob=p[i,j])).assign(**tag))
                certs.append(index[mask].assign(**tag,expected=e,dual=q))
    table = pd.DataFrame(bounds)
    joint = table.groupby(["method","seeds","size"]).feasible.all().reset_index()
    print(joint.query("feasible").groupby("method")["size"].max().to_dict(),flush=True)
    if not pilot:
        labels = b.frame[policy.KEY+policy.ID+["active"]].reset_index(drop=True).join(cols)
        for name,state in states.items():
            labels[name+"_id"] = state
        for name,obj in (("observations",labels),("exact_witness",exact),("bounds",table),
                         ("weights",pd.concat(weights)),("certificates",pd.concat(certs))):
            obj.to_csv(HERE/f"{name}.csv",index=False)
    return matched or (joint.query("method=='exact' and feasible")["size"]>=4).any()


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    print("Exact gate:",run(args.root,args.pilot),flush=True)
