"""Fit cost-sensitive binary comparisons among water-admissible trial actions."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e382"))
import weighted
value=weighted.value
PAIRS=list(combinations(range(4),2))


def fit_pairs(x,g,weighted_examples):
    # World, active date, member, input. Match the two possible observed states to the paired payoff.
    n=x.shape[0]
    x=x.reshape(-1,x.shape[-1])
    y=np.tile(g,(n,1))
    models=[]
    for i,j in PAIRS:
        diff=y[:,j]-y[:,i]
        nonzero=diff!=0
        prefer_j=diff[nonzero]>0
        if not prefer_j.size or np.all(prefer_j==prefer_j[0]):
            models.append(bool(prefer_j[0]) if prefer_j.size else False)
        else:
            mass=np.abs(diff[nonzero]) if weighted_examples else np.ones(nonzero.sum())
            model=LogisticRegression(C=1.,max_iter=1000)
            model.fit(x[nonzero],prefer_j,sample_weight=mass/mass.mean())
            assert np.max(model.n_iter_)<1000
            models.append(model)
    return models


def vote(winners,allowed):
    tally=np.zeros(4,int)
    for prefer_j,(i,j) in zip(winners,PAIRS):
        if allowed[i] and allowed[j]:
            tally[j if prefer_j else i]+=1
    tally[~allowed]=-1
    return int(np.argmax(tally)),int((tally==tally.max()).sum())


def test():
    wins=[True,False,False,True,False,False]
    assert vote(wins,np.array([True,True,True,False]))==(0,3)
    assert vote(wins,np.array([True,True,False,False]))==(1,1)
    assert vote(wins,np.array([True,False,False,False]))==(0,1)


def run(root):
    test()
    baseline=pd.read_csv(weighted.HERE/"decisions.csv").query("method=='learned'").set_index(["seed","sample","world","day","member"])
    rows,metrics=[],[]
    for seed in range(10,15):
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
            train_days=f["training_days"][:-1]
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_fit.npz") as f:
            small=f["day"]
        tests=[value.directions.load(root,seed,"check",w) for w in value.WORLDS]
        actual=[]
        for day,member,codes,arms in tests:
            for a,b in zip((day,member,codes),tests[0][:3]):
                np.testing.assert_array_equal(a,b)
            actual.append(np.stack([[value.physical(arms[n],e)[:,0] for e in (95,120)] for n in value.NAMES],axis=1))
        # World x horizon x action x route.
        actual=np.array(actual)
        for sample,dates in (("12_days",small),("83_days",train_days)):
            x,y,scale,use=value.training(root,seed,dates)
            gain,allow,base=weighted.training_scores(root,seed,dates)
            w,_,_=weighted.prices(gain,allow)
            active=[]
            for d in dates:
                with np.load(root/"e380_action_values"/f"s{seed}"/"raw"/(d+".npz")) as f:
                    active.extend(f["code"]>0)
            train_score=gain[np.asarray(active)]@w
            # Recompute the paired labels in the order used for sensor features.
            yg=-100*(y[...,0]-y[:,:,:,0:1,:,0])/base[:,None,None,None,:]
            check=np.einsum("wdmah,wh->dma",yg,w.reshape(2,2)).reshape(-1,4)
            np.testing.assert_allclose(train_score,check,rtol=0,atol=1e-8)
            center=x.mean(axis=(0,1,2))
            models={m:fit_pairs(x-center,train_score,m=="cost_weighted") for m in ("cost_weighted","equal")}
            targets=-100*(actual-actual[:,:,0:1,:])/base[:,:,None,None]
            paired=np.einsum("whan,wh->na",targets,w.reshape(2,2))
            for world,data in zip(value.WORLDS,tests):
                day,member,codes,arms=data
                query=value.features(arms["off"],np.where(codes>0,6*((codes-1)//3)+12,120))[:,use]/scale[use]
                votes={m:np.column_stack([np.full(len(day),model) if isinstance(model,bool) else model.predict(query-center)
                                          for model in ensemble]) for m,ensemble in models.items()}
                choices={m:np.zeros(len(day),int) for m in ("cost_weighted","equal","regression")}
                for i in np.flatnonzero(codes):
                    pred=np.stack([value.estimate(ox,oy,query[i],True) for ox,oy in zip(x,y)])
                    admissible=((pred-pred[:,0:1])[...,1:]<=[0.,0.,.05]).all(axis=(0,2,3))
                    oracle=paired[i,admissible].max()
                    for method in choices:
                        if method=="regression":
                            choice=weighted.choose(pred,base,w)["learned"]
                            tie=None
                        else:
                            choice,tie=vote(votes[method][i],admissible)
                        assert admissible[choice]
                        choices[method][i]=choice
                        rows.append(dict(seed=seed,sample=sample,world=world,day=day[i],member=member[i],method=method,
                                         choice=value.NAMES[choice],allowed=admissible.sum(),tied=tie,
                                         regret=oracle-paired[i,choice]))
                idx=[(seed,sample,world,d,m) for d,m in zip(day,member)]
                np.testing.assert_array_equal(np.asarray(value.NAMES)[choices["regression"]],baseline.loc[idx,"arm"])
                for method,picks in choices.items():
                    trace=np.stack([arms[value.NAMES[a]][i] for i,a in enumerate(picks)])
                    for end in (95,120):
                        ref=value.physical(arms["off"],end)
                        diff=value.physical(trace,end)-ref
                        mean=diff.mean(0)
                        safe=(mean[1:]<=[0.,0.,.05]).all()
                        pct=-100*mean[0]/ref[:,0].mean()
                        metrics.append(dict(seed=seed,sample=sample,world=world,method=method,end=end,safe=safe,
                                            saving_pct=pct,half=safe and pct>=.5,hurt_water=(diff[:,1:]>[0.,0.,.05]).any(1).sum(),
                                            **dict(zip(value.directions.old.scores.MEASURES,mean))))
    metrics=pd.DataFrame(metrics)
    metrics.to_csv(HERE/"metrics.csv",index=False)
    metrics.groupby(["sample","method","seed"]).half.all().to_csv(HERE/"by_seed.csv")
    pd.DataFrame(rows).to_csv(HERE/"decisions.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
