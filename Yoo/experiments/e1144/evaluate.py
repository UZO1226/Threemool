"""Transfer a training-day schedule distribution from three prefix measurements."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from controls import HERE, RAW, ROOT, TABLES, replay
import bound
sys.path.insert(0, str(HERE.parent/"e1139"))
from assess import stats

BUDGETS = (1., 1.5)
ARMS = ("nearest", "unconditional")


def compare(curves, savings):
    """Interpolate the NH4 rule for each sample at that sample's achieved saving."""
    return np.stack([stats.crossing(c[None,1:],s)[0] if np.isfinite(s) and s>=0 else np.full(4,np.nan)
                     for c,s in zip(curves,savings)])


def delta(values):
    d=values-values[:,:1]
    d[:,:,0]*=-100/values[:,:1,0]
    return d


def neighbors(train, test, ids):
    # The trailing sample axis contains models and members of the same date.
    scale=train.reshape(-1,3).std(0)
    scale=np.where(scale>0,scale,1.)
    dist=cdist(test.reshape(-1,3)/scale, train.reshape(-1,3)/scale)
    by_date=dist.reshape(len(dist),len(ids),-1).min(-1)
    nearest=np.argsort(by_date,kind="stable")[:,:5]
    return nearest.reshape(*test.shape[:-1],5)


def fit_and_transfer():
    bound.RAW=RAW
    paths=[]; features=[]; controls=[]
    for fit in replay.prev.SEEDS:
        with np.load(RAW/f"controls_{fit}.npz") as z,np.load(ROOT/f"e1143/fit_{fit}.npz") as s:
            np.testing.assert_array_equal(z["day"],s["day"])
            if paths:
                np.testing.assert_array_equal(days,z["day"])
            days=z["day"]
            paths.append(s["metrics"].reshape(64,81,5,4).transpose(1,2,0,3))
            controls.append(z["curves"].transpose(0,2,3,1,4))
            features.append(z["features"])
    x=np.array(features)
    lib=np.array(paths)
    n=np.array(controls)
    assignments=np.zeros((8,81),dtype=int)
    daily=np.zeros((2,2,8,81,5,4))
    n_eval=np.zeros((8,81,5,6,4))
    folds=[]
    for fold,held in enumerate(np.array_split(np.arange(81),3)):
        train=np.setdiff1d(np.arange(81),held)
        for direction,src in enumerate((np.arange(4),np.arange(4,8))):
            dest=np.setdiff1d(np.arange(8),src)
            assert not set(train)&set(held) and not set(src)&set(dest)
            assignments[np.ix_(dest,held)]+=1
            tr=x[src][:,train].transpose(1,0,2,3).reshape(len(train),-1,3)
            test=x[dest][:,held]
            near=neighbors(tr,test,train)
            path=lib[dest][:,held]
            training=lib[src][:,train].mean((0,2))
            train_delta=training-training[:,:1]
            train_delta[...,0]*=-100/training[:,0,0].mean()
            n_train=n[src,fold][:,train].mean((0,1,2))
            n_eval[np.ix_(dest,held)]=n[dest,fold][:,held]
            for bi,budget in enumerate(BUDGETS):
                ref=compare(delta(n_train[None]),[budget])[0]
                name=f"fold{fold}_direction{direction}"
                ok=False; status="training N cannot reach budget"
                if np.isfinite(ref).all():
                    result=bound.solve(train_delta,budget,ref,name)
                    status=result["status"];ok="t" in result
                teacher=np.zeros((len(train),64))
                if ok:
                    with np.load(RAW/f"witness_{name}_{budget}.npz") as z:
                        teacher.flat[z["index"]]=z["weight"]
                else:
                    teacher[:,0]=1.
                np.testing.assert_allclose(teacher.sum(-1),1,atol=1e-7,rtol=0)
                for ai,prob in enumerate((teacher[near].mean(-2),teacher.mean(0))):
                    output=(path*prob[...,None]).sum(-2)
                    daily[bi,ai][np.ix_(dest,held)]=output
                np.savez_compressed(RAW/f"assignment_{name}_{budget}.npz", train=train, held=held,
                                    source=src, destination=dest, neighbors=train[near], teacher=teacher)
                folds.append([fold,direction,budget,ok,status])
    assert np.all(assignments==1) and np.isfinite(daily).all()
    np.testing.assert_array_equal(n_eval[:,:,:,0],lib[:,:,:,0])
    policies=daily.mean((2,4))
    n_daily=n_eval.mean((0,2))
    table=pd.DataFrame(folds,columns=["fold","direction","budget","teacher_available","status"])
    table.to_csv(TABLES/"availability.csv",index=False)
    np.savez_compressed(RAW/"daily.npz", day=days, policies=policies, controls=n_daily)
    return days,policies,n_daily,table


def assess(days, policies, controls, availability):
    rows=[]; contrasts=[]; decisions=[]
    for block,idx in [("all",np.arange(81))]+[(str(k+1),g) for k,g in enumerate(np.array_split(np.arange(81),3))]:
        weights=stats.weights(days[idx])
        nc=delta(np.einsum("bd,dqk->bqk",weights,controls[idx]))
        baseline=weights@controls[idx,0]
        for bi,budget in enumerate(BUDGETS):
            gains=[]
            for ai,arm in enumerate(ARMS):
                mean=weights@policies[bi,ai,idx]
                actual=delta(np.stack((baseline,mean),axis=1))[:,1]
                matched=compare(nc,actual[:,0])
                gain=matched-actual
                gains.append(gain)
                stats_by_key={}
                for kind,arr in (("operating",actual),("N_minus_policy",gain)):
                    for j,metric in enumerate(bound.METRICS):
                        s=stats.summary(arr[:,j])
                        rows.append([block,budget,arm,kind,metric,*s])
                        stats_by_key[kind,metric]=s
                if block=="all":
                    limits=bool(actual[0,0]>=budget and np.all(actual[0,1:]<=bound.LIMIT))
                    joint=all(stats_by_key["N_minus_policy",k][1]>0 and stats_by_key["N_minus_policy",k][3]==399
                              for k in ("nh","nh_minutes"))
                    has_teacher=availability.query("budget==@budget").teacher_available.all()
                    passed=bool(has_teacher and limits and joint and gain[0,3]>=0)
                    decisions.append(dict(budget=budget,arm=arm,available=bool(has_teacher),operating=limits,
                                          both_nh=bool(joint),passes=passed))
            for j,metric in enumerate(bound.METRICS[1:],1):
                contrasts.append([block,budget,metric,*stats.summary(gains[0][:,j]-gains[1][:,j])])
    fields=["point","lo","hi","valid"]
    pd.DataFrame(rows,columns=["block","budget","arm","comparison","metric",*fields]).to_csv(TABLES/"results.csv",index=False)
    pd.DataFrame(contrasts,columns=["block","budget","metric",*fields]).to_csv(TABLES/"conditioning.csv",index=False)
    verdict=dict(cells=decisions,primary=all(r["passes"] for r in decisions if r["arm"]=="nearest"))
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(verdict,flush=True)


if __name__=="__main__":
    RAW.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    assess(*fit_and_transfer())
