"""Verify saved trajectories and solve representative choices as single mixed-integer models."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e586 import verify
from e587 import lexical


def joint_values(now, proxy):
    costs=np.concatenate((now[None],proxy))
    groups, programs, width=costs.shape
    table=costs.reshape(-1,width).T/groups
    equality=LinearConstraint(np.column_stack((np.repeat(np.eye(groups),programs,axis=1),np.zeros(groups))),1,1)
    size=table.shape[1]
    integ=np.r_[np.ones(programs),np.zeros(size-programs+1)]
    objective=np.r_[np.zeros(size),1.]
    def optimize(water_only, cap=0.):
        extra=np.ones(width) if water_only else lexical.AIR.astype(float)
        data=np.column_stack((table,-extra))
        limit=np.where(lexical.AIR,0.,cap)
        if water_only:
            data,limit=data[~lexical.AIR],np.zeros((~lexical.AIR).sum())
        cond=LinearConstraint(data,-np.inf,limit)
        bounds=Bounds(np.r_[np.zeros(size),0. if water_only else -np.inf],np.r_[np.ones(size),np.inf])
        sol=milp(objective,integrality=integ,bounds=bounds,constraints=[equality,cond],options={"mip_rel_gap":0.})
        assert sol.success,sol.message
        return sol.fun
    cap=optimize(True)
    return cap,optimize(False,cap+2e-8/groups)


if __name__=="__main__":
    root=Path(sys.argv[1])
    verify.run(root,folder_path=HERE,methods=lexical.METHODS,primary="period")
    records=pd.read_csv(HERE/"decisions.csv")
    for seed, group in records.groupby("seed"):
        with np.load(root/lexical.PROJECT/f"s{seed}"/"forecasts.npz") as f:
            group=group.reset_index(drop=True)
            for field in ("day","member","stage","world"):
                np.testing.assert_array_equal(group[field],f[field])
            for _,cell in group.groupby(["stage","world"]):
                i=cell.index[len(cell)//2]
                proxy=f["proxy"][i]
                cap,air=joint_values(f["current"][i],proxy[np.isfinite(proxy[:,0,0])])
                np.testing.assert_allclose([cap,air],group.loc[i,["slack","air_bound"]].to_numpy(float),atol=2e-5,rtol=0)
    print("Verified 20 independently formulated integer and fractional allocation pairs")
