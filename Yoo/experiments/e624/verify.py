"""Certify the prefix opportunities as substitutions from the unchanged default."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e623.verify import costs
from e624 import prefix


def replacements(totals,allowed,penalties):
    # Zero substitutions leaves the original route active. At most one may replace it per path.
    neutral_choice=totals[:,0]
    target=np.tile([-.5,0,0,.05],2)-neutral_choice.sum(axis=0)
    rows,columns,weight=[],[],[]
    for r in range(len(totals)):
        seen=set()
        for a in np.flatnonzero(allowed[r]):
            change=totals[r,a]-neutral_choice[r]
            if not np.any(change):
                continue
            key=(tuple(change),penalties[r,a])
            if key not in seen:
                seen.add(key)
                rows.append(r)
                columns.append(change)
                weight.append(int(penalties[r,a]))
    if not columns:
        return 0 if (target>=-1e-9).all() else None
    count=len(columns)
    group=csr_matrix((np.ones(count),(rows,np.arange(count))),shape=(len(totals),count))
    res=linprog(weight,A_ub=vstack((group,csr_matrix(np.array(columns).T))),
                b_ub=np.r_[np.ones(len(totals)),target],bounds=(0,1),integrality=1,
                method="highs",options={"mip_rel_gap":0.})
    assert res.status in (0,2)
    if res.status==2:
        return None
    assert (np.rint(res.x)@np.array(columns)<=target+1e-8).all()
    return int(round(res.fun))


def verify(root):
    bounds=pd.read_csv(HERE/"bounds.csv")
    checked=0
    for key,g in bounds.groupby(prefix.KEY):
        seed,stage,world=key
        path=root/prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz"
        with np.load(path) as f:
            code=f["code"]
            original=f["original"]
            adjusted=f["adjusted"]
            neutral=f["neutral"]
        tr=np.concatenate((original,adjusted))
        delta=[]
        for end in (95,120):
            base=costs(neutral,end)
            v=np.stack([costs(path,end)-base for path in tr],axis=1)/len(code)
            v[...,0]*=100/base[:,0].mean()
            delta.append(v)
        totals=np.concatenate(delta,axis=2)
        # The three actual delivered flows completely determine the earlier trajectory.
        allowed=np.ones((len(code),10),bool)
        forks=[allowed.copy()]
        active=np.flatnonzero(code)
        t=15+6*((code[active]-1)//3)
        for j in range(3):
            same=tr[:,active,t+j,0]==tr[0,active,t+j,0]
            allowed[active]&=same.T
            forks.append(allowed.copy())
        for a in range(5):
            rows=allowed[:,a]
            np.testing.assert_array_equal(original[a,rows],original[0,rows])
            np.testing.assert_array_equal(adjusted[a,rows],adjusted[0,rows])
        for row in g.itertuples():
            menu=forks[row.locked].copy()
            if not row.correction:
                menu[:,5:]=False
            minimum=replacements(totals,menu,~forks[-1])
            assert (minimum is not None)==row.feasible, (key,row)
            if minimum is not None:
                assert minimum==row.min_changed
            checked+=1
    print(f"Verified {checked} prefix and recovery menus using binary substitutions")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
