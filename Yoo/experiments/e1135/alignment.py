"""Check per-seed priority alignment on the frozen common neutral states."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from assess import TABLES
from masked import base,ROOT,OUT,save


def residual(values, current):
    ranks=rankdata(values,axis=0)
    ranks-=ranks.mean(axis=0)
    ranks-=current*((ranks*current).sum(axis=0)/(current*current).sum(axis=0))
    return ranks/np.linalg.norm(ranks,axis=0)


def run():
    fb=base.REF
    models=fb.bank()
    with np.load(ROOT/"e1107/dev_raw.npz") as z:
        states=z["state"][:,1:]
        days=z["day"]
    costs=[]
    for fit in base.OLD:
        with np.load(ROOT/f"e1113/dev_raw_{fit}.npz") as z:
            np.testing.assert_array_equal(days,z["day"])
            costs.append(z["daily"][:,1:])
    target=np.mean(costs,axis=0)
    current=rankdata(states[:,:,0],axis=0)
    current-=current.mean(axis=0)
    target_r=residual(target,current)
    priority={}
    results={}
    with np.load(fb.OUT/"calibration.npz") as ref:
        assert not set(ref["day"]) & set(days)
        for arm in ("feasibility","head"):
            sig=fb.signals(models[arm],states).reshape(135,6,32)
            priority[arm]=np.empty_like(sig,dtype=float)
            for j in range(6):
                nh=fb.percentile(ref["nh4"][j],states[:,j,0])
                for k in range(32):
                    priority[arm][:,j,k]=(nh+fb.percentile(ref[arm][j,k],sig[:,j,k]))/2
                combined=fb.decision_score(arm,states[:,j],sig[:,j],ref,j)
                np.testing.assert_allclose(priority[arm][:,j].mean(axis=1),combined,atol=1e-12)
            results[arm]=np.mean(np.sum(residual(priority[arm],current[:,:,None])*target_r[:,:,None],axis=0),axis=0)
    diff=results["feasibility"]-results["head"]
    boot=np.random.default_rng(1135).choice(diff,(3999,32),replace=True).mean(axis=1)
    save("alignment",day=days,nh=states[:,:,0],target=target,**priority)
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(seed=np.arange(32),F=results["feasibility"],H=results["head"],F_minus_H=diff)).to_csv(TABLES/"seeds.csv",index=False)
    low,high=np.quantile(boot,[.025,.975])
    pd.DataFrame([dict(F=results["feasibility"].mean(),H=results["head"].mean(),F_minus_H=diff.mean(),
                       seed_lo=low,seed_hi=high,positive=int(sum(diff>0)))]).to_csv(TABLES/"alignment.csv",index=False)
    print("Neutral-state priority alignment",diff.mean(),low,high,flush=True)


if __name__=="__main__":
    run()
