"""Measure the source-optimal air saving compatible with the other simulated plant."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e476"))
import opportunity as opp

info = opp.info


def compatible(cost, source):
    n,k,_,_ = cost.shape
    raw = cost.reshape(n*k,4,4)
    one = np.repeat(np.eye(n),k,axis=1)
    caps = np.tile(info.LIMIT,4)
    physical = np.column_stack((raw.reshape(n*k,16).T,np.zeros(16)))
    objective_rows = np.column_stack((raw[:,source,0].T,np.ones(2)))
    result = milp(np.r_[np.zeros(n*k),-1.],
                  integrality=np.r_[np.ones(n*k),0],bounds=Bounds(np.r_[np.zeros(n*k),-np.inf],np.r_[np.ones(n*k),np.inf]),
                  constraints=[LinearConstraint(np.column_stack((one,np.zeros(n))),1,1),
                               LinearConstraint(physical,-np.inf,caps),LinearConstraint(objective_rows,-np.inf,0)],
                  options={"mip_rel_gap":1e-10})
    if result.status==2:
        return None,None
    assert result.success,result.message
    decision = result.x[:-1].reshape(n,k).argmax(1)
    total = cost[np.arange(n),decision].sum(0)
    best = -total[source,0].max()
    np.testing.assert_allclose(best,-result.fun,atol=1e-7,rtol=0)
    assert (total<=info.LIMIT+1e-8).all()
    # In the independent alternative-to-zero formulation a strictly higher
    # source minimum must be infeasible with the same target conditions.
    shifted = cost.copy()
    shifted[:,:,source,0] += (best+1e-5-.5)/n
    assert info.feasible(shifted,False) is None
    return best,decision


def run(root, smoke):
    old = pd.read_csv(HERE.parent/"e472"/"bounds.csv").query("method=='day'").set_index(["seed","stage"])
    rows,meters,witness = [],[],[]
    for seed in ([10] if smoke else range(10,15)):
        for stage in info.assign.STAGES:
            cases = [info.read(root,seed,stage,w) for w in info.assign.WORLDS]
            days,ids,delta,off = opp.deletions.daily_data(cases)
            # Full-period counterpart of the deletion analysis.
            scale = np.ones(off.shape[1:])/len(ids)
            scale[:,0] = 100./off[:,:,0].sum(0)
            cost = delta*scale
            for i,source_name in enumerate(info.assign.WORLDS):
                source = [2*i,2*i+1]
                target = [2*(1-i),2*(1-i)+1]
                ctx = dict(seed=seed,stage=stage,source=source_name)
                _,best,policy = opp.capacity.optimize(cost[:,:,source])
                shared_best,shared = compatible(cost,source)
                assert (shared is not None)==old.loc[(seed,stage),"passed"]
                assert shared is None or (policy is not None and shared_best<=best+1e-7)
                record = dict(**ctx,best_pct=best,compatible_pct=shared_best,
                              min_loss_pp=None if shared is None else max(0.,best-shared_best),
                              optimal_compatible=shared is not None and best-shared_best<=1e-7,
                              source_pass=best is not None and best>=.5-1e-8,
                              transferred=False)
                for name,choice in (("source",policy),("compatible",shared)):
                    if choice is None:
                        continue
                    total = cost[np.arange(len(days)),choice].sum(0)
                    opp.deletions.verify(cases,ids,choice,(),total)
                    witness.extend(dict(**ctx,policy=name,day=d,mask=m) for d,m in zip(days,info.MASKS[choice]))
                    for wi,w in enumerate(info.assign.WORLDS):
                        for j,end in enumerate((95,120)):
                            air,nh,do,mean = total[2*wi+j]
                            meters.append(dict(**ctx,policy=name,world=w,end=end,saving_pct=-air,nh=nh,do=do,mean_nh4=mean))
                    if name=="source":
                        record.update(target_pct=-total[target,0].max(),
                                      target_water=(total[target,1:]<=info.LIMIT[1:]+1e-8).all(),
                                      transferred=(total<=info.LIMIT+1e-8).all())
                rows.append(record)
            print(seed,stage,"source and compatible optima verified",flush=True)
    if not smoke:
        for name,records in (("bounds",rows),("metrics",meters),("witness",witness)):
            pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    run(a.root,a.smoke)
