"""Recheck the paired bounds by substituting alternatives into a reference program."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack
from combined_options import HERE,MENUS,cell,policy,first


def substitute(cost,penalty):
    n,k,h = cost.shape
    diff = (cost[:,1:]-cost[:,:1]).reshape(-1,h)
    objective = penalty[:,1:].ravel()
    remaining = np.tile(policy.LIMIT,h//4)-cost[:,0].sum(axis=0)
    useful = (diff!=0).any(axis=1)
    if not useful.any():
        return 0 if (remaining>=-1e-9).all() else None
    rows = np.repeat(np.arange(n),k-1)[useful]
    count = len(rows)
    one = csr_matrix((np.ones(count),(rows,np.arange(count))),shape=(n,count))
    terms = vstack((one,csr_matrix(diff[useful].T)))
    result = linprog(objective[useful],A_ub=terms,b_ub=np.r_[np.ones(n),remaining],
                     bounds=(0,1),integrality=1,method="highs",options={"mip_rel_gap":0})
    assert result.status in (0,2),result.message
    if result.status==2:
        return None
    pick = np.rint(result.x)
    assert (one@pick<=1).all() and (pick@diff[useful]<=remaining+1e-8).all()
    return int(round(result.fun))


def run(root):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    expected = pd.read_csv(HERE/"bounds.csv").query("scope=='paired'").set_index(["seed","stage","menu"])
    checked = 0
    for seed in range(10,15):
        for stage in ("fit","check"):
            costs,equality = [],[]
            for world in ("raw","refit"):
                d,m,paths,off,_,same = cell(root,(seed,stage,world),calendar,feedback)
                equality.append(same)
                for end in first.ENDS:
                    base = first.costs(off,end)
                    a = np.stack([first.costs(p,end) for p in paths],axis=1)
                    terms = (a-base[:,None])/len(d)
                    terms[...,0] *= 100/base[:,0].mean()
                    costs.append(terms)
            total = np.concatenate(costs,axis=2)
            eq = np.stack(equality)
            for menu,arms in MENUS.items():
                row = expected.loc[seed,stage,menu]
                penalties = [(np.zeros(total.shape[:2],int),0)]
                if menu=="combined":
                    penalties = [(~eq.any(axis=-1).all(axis=0),row.min_physical),
                                 (~eq.all(axis=0).any(axis=-1),row.min_common)]
                for penalty,target in penalties:
                    n = substitute(total[:,arms],penalty[:,arms])
                    assert (n is not None)==row.possible and (n is None or n==target)
                    checked+=1
    print(f"{checked} paired certificates verified")


if __name__=="__main__":
    run(Path(sys.argv[1]))
