"""Independently recover physical and sensor decisions on each repriced route."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from cross import METHODS, PROJECT, budget, dose


def check(root,seed):
    folder=f"s{seed}"
    saved=pd.read_csv(root/PROJECT/folder/"metrics.csv").set_index(["stage","world","method","end"])
    for stage in ("fit","check"):
        for world in dose.pi.WORLDS:
            day,member,code,_,state,_,_=dose.program(root,folder,stage,world)
            r=np.flatnonzero(state["neighbors"]>0)
            t0=15+6*((code[r]-1)//3)
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
            for method in METHODS:
                with np.load(root/PROJECT/folder/f"{stage}_{world}_{method}.npz") as f:
                    np.testing.assert_array_equal(day,f["day"])
                    np.testing.assert_array_equal(member,f["member"])
                    trace,audit,mask=f["trace"],f["audit"],f["mask"]
                spent=np.zeros(len(r))
                prefix=state["at45"][r]%2
                for j in range(3):
                    t=t0+j
                    base,goal,other=audit[r,t].T
                    air,nh,do=trace[r,t-1].T
                    air0,nh0,do0=trace[r,t-2].T
                    nh,do,nh0,do0=[v.astype(np.float32).astype(float) for v in (nh,do,nh0,do0)]
                    target=np.clip(air+4000*(nh-nh0)+1600*(nh-3.2),0,9000)
                    if method=="opposite_budget":
                        target=np.minimum(target,base+4*np.maximum(0.,budget.CAP-spent))
                    np.testing.assert_allclose(goal,target,rtol=0,atol=1e-8)
                    wanted=base+np.clip(target-base,-450.,450.)
                    diff=other-base
                    allowed=(diff*(wanted-base)>0)&(abs(diff)<=abs(wanted-base))
                    for i,row in enumerate(r):
                        signs=(nh[i]-nh0[i],do0[i]-do[i],air0[i]-air[i])
                        if j==0:
                            rule=int(diff[i]>0) if allowed[i] else (state["at45"][row]>>1)&1
                        else:
                            rule=state["rule60" if j==1 else "rule75"][row]
                        prefix[i]=dose.allowed_action(int(rule),signs,int(state["parent"][row]),int(prefix[i]),j+1)
                    expected=np.where(allowed&np.where(prefix&(1<<(j+1)),diff>0,diff<0),other,base)
                    np.testing.assert_array_equal(trace[r,t,0],expected)
                    spent+=np.maximum(0.,expected-base)*.25
                np.testing.assert_array_equal(prefix,mask[r])
                for end in (95,120):
                    costs=[]
                    for tr in (trace,neutral):
                        a,h,o=tr[:,:end].transpose(2,0,1)
                        costs.append(np.array([.25*a.sum()/len(a),15*(h>4).sum()/len(a),15*(o>2).sum()/len(a),h.mean()]))
                    d=costs[0]-costs[1]
                    ref=saved.loc[stage,world,method,end]
                    np.testing.assert_allclose(np.r_[-100*d[0]/costs[1][0],d],ref[["saving","air","nh","do","mean_nh"]].to_numpy(float),rtol=0,atol=1e-8)
    print(seed,"physical requests, directions, final masks and integrals verified",flush=True)


if __name__=="__main__":
    for s in range(10,15):
        check(Path(sys.argv[1]),s)
