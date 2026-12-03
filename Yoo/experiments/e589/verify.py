"""Independently test feasibility at the exact 0.5 percent target without optimizing savings."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e588 import extend


def threshold(root, seed, stage):
    columns=[]
    for world in extend.pi.WORLDS:
        days, _, rules, paths, neutral=extend.load(root,seed,stage,world)
        rr=np.arange(len(days))
        for end in (95,120,191):
            def measures(x):
                a,n,o=np.moveaxis(x[...,:end,:],-1,0)
                return np.stack((.25*a.sum(-1),15*(n>4).sum(-1),15*(o>2).sum(-1),n.mean(-1)),axis=-1)
            off=measures(neutral)
            cost=measures(paths)[rules,rr]-off
            # Air supply delta plus the target volume; water terms use their original physical units.
            cost[...,0]+=.005*off[:,0].mean()
            cost[...,3]-=.05
            columns.append(cost)
    cube=np.concatenate(columns,axis=-1).swapaxes(0,1)
    types=[np.unique(row,axis=0) for row in cube]
    index=np.repeat(np.arange(len(types)),[len(v) for v in types])
    costs=np.concatenate(types)
    # Normalizing each inequality by a positive column scale leaves feasibility unchanged.
    costs/=np.maximum(np.abs(costs).max(0),1.)
    equality=csr_matrix((np.ones(len(index)),(index,np.arange(len(index)))),shape=(len(types),len(index)))
    result=milp(np.zeros(len(costs)),integrality=np.ones(len(costs)),bounds=Bounds(0.,1.),
                constraints=[LinearConstraint(equality,1.,1.),LinearConstraint(csr_matrix(costs.T),-np.inf,0.)],
                options={"mip_rel_gap":0.,"mip_feasibility_tolerance":1e-9})
    assert result.status in (0,2),result.message
    if result.success:
        chosen=np.flatnonzero(result.x.round())
        np.testing.assert_array_equal(index[chosen],np.arange(len(types)))
        assert costs[chosen].sum(0).max()<1e-7
    return result.success


if __name__=="__main__":
    root=Path(sys.argv[1])
    table=pd.read_csv(HERE/"bounds.csv").query("mode=='long'")
    assert len(table)==10
    for r in table.itertuples():
        assert threshold(root,r.seed,r.stage)==r.half
    print("10 integer feasibility problems independently agree with the three-endpoint verdict")
