"""Plan committed airflow multiplier pairs with a feedback reference command."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e224"))
from shared_schedule import BINS, inputs, park

GRID = (.80, .90, 1., 1.10)
ARMS = ("fixed100","fixed95","fixed90","front","pair")


def dataset(root):
    _, prep = park.choices.folds.paths(root/"e139/main",108)
    return park.choices.folds.load_days(prep/"data.pkl")


def features(state, exo):
    return np.column_stack([state, exo[:, :4]])


def train(root):
    dates, _, _ = inputs(root,"raw")
    split, records = dataset(root)
    def samples(days):
        rows = [records[d] for d in days]
        return (np.vstack([features(d["state"][1:95],d["exo"][1:95]) for d in rows]),
                np.concatenate([d["air"][1:95] for d in rows]))
    x,y = samples(split["train"])
    assert x.shape==(108*94,9) and not set(dates)&set(split["train"])
    model=HistGradientBoostingRegressor(max_iter=300,learning_rate=.05,random_state=0).fit(x,y)
    dest=root/"e225"
    dest.mkdir(exist_ok=True)
    tmp=dest/"feedback.part.joblib"
    joblib.dump(model,tmp)
    tmp.replace(dest/"feedback.joblib")
    scores={}
    for label,days in (("train",split["train"]),("dev",dates)):
        x,y=samples(days)
        scores[label]=dict(days=len(days),rows=len(y),r2=model.score(x,y),mae=np.abs(y-model.predict(x)).mean())
    (dest/"fit.json").write_text(json.dumps(scores,indent=2))
    print(scores,flush=True)


def command(model, state, exo, scale, lower):
    requested=model.predict(features(state,exo))*scale
    band=np.searchsorted(BINS,state[:,0].astype(np.float32))
    return np.clip(np.maximum(requested,lower[band]),0.,9000.)


def candidates(arm):
    return np.array(list(itertools.product(GRID,GRID if arm=="pair" else [1.])))


def pick(scores,pairs):
    reference=np.flatnonzero((pairs==1.).all(1)).item()
    # (episodes, candidates, planning members, metrics).
    safe=(scores[...,1:]<=scores[:,reference:reference+1,:,1:]+[.05+1e-12,0.,0.]).all(axis=(-1,-2))
    assert safe[:,reference].all()
    j=np.where(safe,scores[...,0].mean(-1),np.inf).argmin(1)
    return pairs[j]


def forecasts(dyn, model, lower, state, prev_zone, exo, fraction, start, pairs):
    n,k=len(state),len(pairs)
    end=min(start+12,95)
    totals=np.empty((n,k,5,4))
    for m in range(5):
        s=np.repeat(state,k,axis=0)
        prev=np.repeat(prev_zone,k,axis=0)
        member=np.full(n*k,m)
        sums=np.zeros((n*k,4))
        for t in range(start,end):
            e=np.repeat(exo[:,t],k,axis=0)
            scale=np.tile(pairs[:,int(t-start>=6)],n)
            flow=command(model,s,e,scale,lower)
            air=park.action_to_air(park.air_to_action(flow))
            zone=air[:,None]*np.repeat(fraction[:,t],k,axis=0)
            s=dyn.step(s,e,zone,prev,member)
            prev=zone
            sums+=np.c_[air/4,s[:,0],15*(s[:,0]>4),15*(s[:,2:].max(1)>2)]
        sums[:,1]/=end-start
        totals[:,:,m]=sums.reshape(n,k,4)
    return totals


def run(root,world,shard):
    all_days,env,lower=inputs(root,world)
    days=all_days[shard::2]
    split,records=dataset(root)
    past=sorted(set(split["train"])|set(split["val"]))
    episodes=[(d,m) for d in days for m in range(5)]
    source=[max(p for p in past if p<d) for d,_ in episodes]
    exo=np.stack([records[d]["exo"] for d in source])
    fraction=np.stack([records[d]["frac"] for d in source])
    model=joblib.load(root/"e225/feedback.joblib")
    out=root/"e225"/world
    out.mkdir(exist_ok=True)
    for arm in ARMS:
        dest=out/f"{arm}_{shard}.npz"
        if dest.exists():
            continue
        env.reset(episodes)
        trace,scales,score=[],[],[]
        for t in range(95):
            if t%12==0:
                if arm.startswith("fixed"):
                    chosen=np.full((len(episodes),2),int(arm[5:])/100)
                else:
                    pairs=candidates(arm)
                    v=forecasts(env.dyn,model,lower,env.state,env.prev_zone,exo,fraction,t,pairs)
                    chosen=pick(v,pairs)
                    score.append(v)
                    if t==0:
                        np.testing.assert_array_equal(chosen,np.repeat(chosen[::5],5,axis=0))
                scales.append(chosen)
            a=command(model,env.state,env.x["exo"][:,t],chosen[:,int(t%12>=6)],lower)
            _,_,_,done,info=env.step(park.air_to_action(a))
            trace.append(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)])
        assert done
        tmp=dest.with_suffix(".part.npz")
        np.savez_compressed(tmp,day=[d for d,_ in episodes],member=env.member,source=source,
                            trace=np.stack(trace,1),scales=np.stack(scales),scores=np.asarray(score))
        tmp.replace(dest)
        print(world,shard,arm,"complete",len(episodes),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("fit","raw","refit"))
    p.add_argument("shard",type=int,choices=(0,1),nargs="?")
    a=p.parse_args()
    if a.world=="fit":
        train(a.root)
    else:
        if a.shard is None:
            p.error("a simulation requires a shard")
        run(a.root,a.world,a.shard)
