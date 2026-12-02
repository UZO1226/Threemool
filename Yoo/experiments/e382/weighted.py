"""Learn air scenario weights on paired past action values under pointwise water limits."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e380"))
import value

METHODS=("learned","uniform","min_period","min_route")


def prices(gain,allow):
    # gain is route x action x scenario; forbidden choices are removed from both programs.
    n,_,k=gain.shape
    i,a=np.nonzero(allow)
    g=gain[i,a]
    ids=csr_matrix((np.ones(len(i)),(i,np.arange(len(i)))),shape=(n,len(i)))
    dual=linprog(np.r_[np.zeros(k),np.ones(n)/n],A_ub=hstack((csr_matrix(g),-ids.T)),
                 b_ub=np.zeros(len(i)),A_eq=[np.r_[np.ones(k),np.zeros(n)]],b_eq=[1.],
                 bounds=[(0,None)]*k+[(None,None)]*n,method="highs")
    primal=linprog(np.r_[np.zeros(len(i)),-1.],A_eq=hstack((ids,csr_matrix((n,1)))),b_eq=np.ones(n),
                   A_ub=np.column_stack((-g.T/n,np.ones(k))),b_ub=np.zeros(k),
                   bounds=[(0,None)]*len(i)+[(None,None)],method="highs")
    assert primal.success and dual.success,(primal.message,dual.message)
    w=np.maximum(dual.x[:k],0)
    w/=w.sum()
    envelope=np.where(allow,gain@w,-np.inf).max(1).mean()
    np.testing.assert_allclose([envelope,-primal.fun],dual.fun,rtol=0,atol=1e-7)
    fractional=np.bincount(i,weights=(primal.x[:-1]>1e-7).astype(int),minlength=n)>1
    return w,dual.fun,int(fractional.sum())


def test():
    gain=np.array([[[0.,0.],[2.,0.],[0.,2.]]])
    mask=np.ones((1,3),bool)
    w,score,n=prices(gain,mask)
    np.testing.assert_allclose(w,[.5,.5])
    np.testing.assert_allclose(score,1.)
    assert n==1
    mask[0,2]=False
    np.testing.assert_allclose(prices(gain,mask)[1],0.,atol=1e-9)


def training_scores(root,seed,dates):
    cost=[]
    for world in value.WORLDS:
        rows=[]
        for day in dates:
            with np.load(root/"e380_action_values"/f"s{seed}"/world/(day+".npz")) as f:
                np.testing.assert_array_equal(f["day"],[day]*5)
                np.testing.assert_array_equal(f["member"],np.arange(5))
                rows.append(f["cost"].transpose(1,0,2,3))
        cost.append(np.concatenate(rows))
    cost=np.stack(cost)
    base=cost[:,:,0,:,0].mean(1)
    delta=cost-cost[:,:,:1]
    allow=(delta[...,1:]<=[0.,0.,.05]).all(axis=(0,3,4))
    gains=(-100*delta[...,0]/base[:,None,None,:]).transpose(1,2,0,3)
    assert allow[:,0].all()
    return gains.reshape(*allow.shape,4),allow,base


def choose(pred,base,w):
    delta=pred-pred[:,0:1]
    ok=(delta[...,1:]<=[0.,0.,.05]).all(axis=(0,2,3))
    gain=(-100*delta[...,0]/base[:,None,:]).transpose(1,0,2).reshape(4,4)
    assert ok[0]
    return {"learned":int(np.argmax(np.where(ok,gain@w,-np.inf))),
            "uniform":int(np.argmax(np.where(ok,gain.mean(1),-np.inf))),
            "min_period":int(np.argmax(np.where(ok,gain.min(1),-np.inf))),
            "min_route":value.select(pred)}


def run(root,seeds,out,baseline_dir):
    test()
    scores,decisions,weights=[],[],[]
    baseline=pd.read_csv(baseline_dir/"decisions.csv").query("model=='local'").set_index(["seed","sample","world","day","member"])
    for seed in seeds:
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
            dates=f["training_days"][:-1]
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_fit.npz") as f:
            small=f["day"]
        for sample,days in (("12_days",small),("83_days",dates)):
            gain,allow,base=training_scores(root,seed,days)
            w,upper,fractional=prices(gain,allow)
            weights.append(dict(seed=seed,sample=sample,lp_pct=upper,fractional=fractional,
                                **dict(zip(("raw_day","raw_total","refit_day","refit_total"),w))))
            training=value.training(root,seed,days)
            for world in value.WORLDS:
                day,member,codes,arms=value.directions.load(root,seed,"check",world)
                assert pd.Timestamp(str(dates[-1]))+pd.Timedelta(days=1)<pd.Timestamp(str(min(day)))
                x=value.features(arms["off"],np.where(codes>0,6*((codes-1)//3)+12,120))
                selections={m:np.zeros(len(day),int) for m in METHODS}
                if training is not None:
                    obs,y,scale,use=training
                    for i in np.flatnonzero(codes):
                        pred=np.stack([value.estimate(ox,oy,x[i,use]/scale[use],True) for ox,oy in zip(obs,y)])
                        for m,j in choose(pred,base,w).items():
                            selections[m][i]=j
                for m,choices in selections.items():
                    key=dict(seed=seed,sample=sample,world=world,method=m)
                    if m=="min_route":
                        lookup=[(seed,sample,world,d,k) for d,k in zip(day,member)]
                        np.testing.assert_array_equal(np.asarray(value.NAMES)[choices],baseline.loc[lookup,"arm"])
                    decisions.extend(dict(**key,day=d,member=k,arm=value.NAMES[j])
                                     for d,k,j in zip(day,member,choices))
                    trace=np.stack([arms[value.NAMES[j]][i] for i,j in enumerate(choices)])
                    for end in (95,120):
                        ref=value.physical(arms["off"],end)
                        delta=value.physical(trace,end)-ref
                        mean=delta.mean(0)
                        pct=-100*mean[0]/ref[:,0].mean()
                        safe=(mean[1:]<=[0,0,.05]).all()
                        scores.append(dict(**key,end=end,saving_pct=pct,safe=safe,half=safe and pct>=.5,
                                           hurt_water=(delta[:,1:]>[0,0,.05]).any(1).sum(),
                                           **dict(zip(value.directions.old.scores.MEASURES,mean))))
        print(seed,"verified",flush=True)
    scores=pd.DataFrame(scores)
    for name,data in (("weights",weights),("metrics",scores),("decisions",decisions)):
        pd.DataFrame(data).to_csv(out/(name+".csv"),index=False)
    scores.groupby(["sample","method","seed"]).half.all().to_csv(out/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",choices=range(10,15),default=list(range(10,15)))
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--baseline",type=Path,default=value.HERE)
    args=p.parse_args()
    if args.out.resolve()==HERE and sorted(args.seeds)!=list(range(10,15)):
        p.error("Partial results require a separate output directory.")
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.root,args.seeds,args.out,args.baseline)
