"""Select a guarded trial from multi-output local estimates on distinct past dates."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e378"))
import directions
from measurement import features
NAMES=("off","cut","raise","both")
WORLDS=("raw","refit")
physical=directions.old.scores.physical


def estimate(x,cost,query,local):
    # Date, ensemble member, action, horizon, metric. Each contributing date gets one vote.
    n=len(x)
    if not local:
        return cost.mean(axis=(0,1))
    dist=np.square(x-query).sum(axis=-1)
    nearest=dist.min(1)
    k=min(5,n)
    boundary=np.partition(nearest,k-1)[k-1]
    close=nearest<boundary
    at=nearest==boundary
    date_weight=(close+at*((k-close.sum())/at.sum()))/k
    member_weight=dist==nearest[:,None]
    weights=date_weight[:,None]*member_weight/member_weight.sum(1)[:,None]
    np.testing.assert_allclose(weights.sum(),1.,atol=1e-12,rtol=0)
    return np.einsum("dm,dmahi->ahi",weights,cost)


def select(predictions):
    base=predictions[:,0:1]
    delta=predictions-base
    ok=(delta[:,:,:,1:]<=[0.,0.,.05]).all(axis=(0,2,3))
    pct=(-100*delta[:,:,:,0]/base[:,:,:,0]).min(axis=(0,2))
    assert ok[0] and pct[0]==0
    return int(np.argmax(np.where(ok,pct,-np.inf)))


def test():
    x=np.arange(6.)[:,None,None]*np.ones((1,5,1))
    x[-1]=4
    c=np.arange(6.)[:,None,None,None,None]*np.ones((1,5,4,2,4))
    got=estimate(x,c,np.zeros(1),True)
    # Four closer dates plus half each of two dates tied at distance four.
    np.testing.assert_allclose(got,(0+1+2+3+.5*4+.5*5)/5)
    c=np.ones((2,4,2,4))*10
    c[:,1,:,0]=9
    c[:,2,:,0]=8
    c[1,2,1,1]=11
    assert select(c)==1
    c[:,1,:,0]=10
    assert select(c)==0


def training(root,seed,dates):
    raw_x,raw_y=[],[]
    for w in WORLDS:
        x,y=[],[]
        for d in dates:
            with np.load(root/"e380_action_values"/f"s{seed}"/w/(d+".npz")) as f:
                code=f["code"]
                assert len(set(code))==1
                np.testing.assert_array_equal(f["day"],[d]*5)
                np.testing.assert_array_equal(f["member"],np.arange(5))
                if code[0]:
                    x.append(f["x"])
                    y.append(f["cost"].transpose(1,0,2,3))
        if not x:
            return None
        raw_x.append(np.stack(x))
        raw_y.append(np.stack(y))
    assert raw_x[0].shape==raw_x[1].shape
    arr=np.array(raw_x)
    scale=arr.reshape(-1,arr.shape[-1]).std(0)
    use=scale>0
    return arr[...,use]/scale[use],np.array(raw_y),scale,use


def run(root,seeds,out):
    test()
    metrics,actions,errors=[],[],[]
    for seed in seeds:
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
            days=f["training_days"][:-1]
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_fit.npz") as f:
            small=f["day"]
        assert len(days)==83 and len(small)==12 and set(small)<=set(days)
        for sample,source in (("12_days",small),("83_days",days)):
            train=training(root,seed,source)
            for widx,world in enumerate(WORLDS):
                day,member,codes,arms=directions.load(root,seed,"check",world)
                assert pd.Timestamp(str(days[-1]))+pd.Timedelta(days=1)<pd.Timestamp(str(min(day)))
                base=arms["off"]
                starts=np.where(codes>0,6*((codes-1)//3)+12,120)
                x=features(base,starts)
                cost=np.stack([[physical(arms[n],e) for e in (95,120)] for n in NAMES]).transpose(2,0,1,3)
                for model in ("local","global"):
                    key=dict(seed=seed,world=world,sample=sample,model=model)
                    chosen=np.zeros(len(day),int)
                    for i in np.flatnonzero(codes):
                        if train is None:
                            continue
                        obs,y,scale,use=train
                        pred=np.stack([estimate(ox,oy,x[i,use]/scale[use],model=="local") for ox,oy in zip(obs,y)])
                        chosen[i]=select(pred)
                        forecast=pred[widx]-pred[widx,0]
                        observed=cost[i]-cost[i,0]
                        for a in (1,2,3):
                            for h,e in enumerate((95,120)):
                                err=forecast[a,h]-observed[a,h]
                                errors.append(dict(**key,day=day[i],member=member[i],arm=NAMES[a],end=e,
                                                   **dict(zip(directions.old.scores.MEASURES,err))))
                    actions.extend(dict(**key,day=d,member=m,active=bool(c),arm=NAMES[a])
                                   for d,m,c,a in zip(day,member,codes,chosen))
                    actual=cost[np.arange(len(day)),chosen]
                    for h,e in enumerate((95,120)):
                        trace=np.stack([arms[NAMES[a]][i] for i,a in enumerate(chosen)])
                        np.testing.assert_array_equal(physical(trace,e),actual[:,h])
                        diff=(actual[:,h]-cost[:,0,h]).mean(0)
                        pct=-100*diff[0]/cost[:,0,h,0].mean()
                        safe=(diff[1:]<=[0.,0.,.05]).all()
                        metrics.append(dict(**key,end=e,**dict(zip(directions.old.scores.MEASURES,diff)),
                                            saving_pct=pct,safe=safe,half=safe and pct>=.5))
    results=pd.DataFrame(metrics)
    results.groupby(["sample","model","seed"]).half.all().to_csv(out/"by_seed.csv")
    for name,rows in (("metrics",metrics),("decisions",actions),("prediction_errors",errors)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",choices=range(10,15),default=list(range(10,15)))
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    if args.out.resolve()==HERE and sorted(args.seeds)!=list(range(10,15)):
        p.error("Partial results require a separate output directory.")
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.root,args.seeds,args.out)
