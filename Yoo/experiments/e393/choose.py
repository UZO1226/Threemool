"""Fit paired action comparisons and apply them immediately after the measured first step."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e384"))
import ranking
sys.path.insert(0,str(HERE.parent/"e388"))
import forecast_day as online

weighted, value, pi = ranking.weighted, ranking.value, online.pi
PROJECT = "e393_probe_policy"


def learn(root,seed,*,cost_project="e393_probe_costs"):
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as rules:
        days=rules["training_days"][:-1]
    x,_,scale,use=value.training(root,seed,days)
    gain,allow,denom=weighted.training_scores(root,seed,days)
    weights,_,_=weighted.prices(gain,allow)
    inputs,costs=[],[]
    for world in value.WORLDS:
        pre,values=[],[]
        for d in days:
            file=Path(f"s{seed}")/world/(d+".npz")
            with np.load(root/cost_project/file) as new, np.load(root/"e380_action_values"/file) as old, \
                 np.load(root/"e385_start_authority"/file) as auth:
                for f in (new,auth):
                    for field in ("day","member","code"):
                        np.testing.assert_array_equal(f[field],old[field])
                if old["code"][0]:
                    pre.append(np.column_stack((old["x"],auth["authority"],new["response"][:,1:])))
                    costs_day=np.concatenate((new["cost"],old["cost"][:1]),axis=0)
                    values.append(costs_day.swapaxes(0,1))
        inputs.append(np.stack(pre))
        costs.append(np.stack(values))
    inputs,costs=np.stack(inputs),np.stack(costs)
    assert inputs.shape[:3]==x.shape[:3]
    diff=costs[:,:,:,:4,:,0]-costs[:,:,:,4:5,:,0]
    target=np.einsum("wdmah,wh->dma",diff,-100*weights.reshape(2,2)/denom).reshape(-1,4)
    models=[]
    for n in (9,11):
        raw=inputs[...,:n]
        center=raw.mean(axis=(0,1,2))
        std=raw.reshape(-1,n).std(0)
        scale_x=np.where(std>0,std,1.)
        models.append((center,scale_x,ranking.fit_pairs((raw-center)/scale_x,target,True)))
    return x,costs,scale,use,models


def decide(pre,change,learned):
    x,costs,scale,use,models=learned
    query=pre[:,:6][:,use]/scale[use]
    winners=[]
    for model,raw in zip(models,(pre,np.column_stack((pre,change)))):
        center,std,pairs=model
        z=(raw-center)/std
        winners.append(np.column_stack([np.full(len(z),p) if isinstance(p,bool) else p.predict(z) for p in pairs]))
    picks=np.zeros((len(pre),2),int)
    available=np.zeros(len(pre),int)
    for i,q in enumerate(query):
        pred=np.stack([value.estimate(s,c,q,True) for s,c in zip(x,costs)])
        ok=(pred[:,:4,:,1:] - pred[:,4:5,:,1:] <= [0.,0.,.05]).all(axis=(0,2,3))
        available[i]=ok.sum()
        if ok.any():
            for j,win in enumerate(winners):
                picks[i,j]=ranking.vote(win[i],ok)[0]
    return picks,available


def run(root,seed,*,prefix="cut",cost_project="e393_probe_costs",project=PROJECT):
    assert prefix in ("cut","off")
    first_mode=value.NAMES.index(prefix)
    study=pi.HistoricalStudy(seed,root/project)
    learned=learn(root,seed,cost_project=cost_project)
    for world in value.WORLDS:
        dest=study.out/(world+".npz")
        if dest.exists():
            continue
        day,member,codes,arms=value.directions.load(root,seed,"check",world)
        starts=np.where(codes,6*((codes-1)//3)+12,120)
        first=np.zeros((len(day),9)); change=np.zeros((len(day),2))
        picks=np.zeros((len(day),2),int); available=np.zeros(len(day),int)
        visits=np.zeros((len(day),2),int)
        def switch(t,obs,log,base,goal,candidate,accepted):
            init=np.flatnonzero(starts==t)
            if len(init):
                delta=np.where(accepted[init],candidate[init]-base[init],0.)
                first[init]=np.column_stack((online.observed_query(t,init,obs,log),base[init],
                                             goal[init]-base[init],delta))
                visits[init,0]+=1
            rows=np.flatnonzero(starts+1==t)
            if len(rows):
                now=np.column_stack((obs[rows,0],obs[rows,2:5].max(1))).astype(float)
                change[rows]=now-first[rows,:2]
                np.testing.assert_allclose(log[-1][rows,0], first[rows,6]+first_mode*np.minimum(first[rows,8],0.),
                                           atol=1e-9,rtol=0)
                picks[rows],available[rows]=decide(first[rows],change[rows],learned)
                visits[rows,1]+=1
            mode=np.where(t==starts,first_mode,picks[:,1])
            take=(((mode&1)>0)&(candidate<base))|(((mode&2)>0)&(candidate>base))
            return (t>=starts)&(t<starts+6)&take
        trace,_=pi.simulate(study,world,study.dates["check"],codes,"both",initial_pulse=False,recovery_switch=switch)
        np.testing.assert_array_equal(visits,np.tile((codes>0)[:,None],(1,2)))
        active=np.flatnonzero(codes)
        with np.load(root/"e392_single_step_probe"/f"s{seed}"/"check"/world/(prefix+".npz")) as source:
            paths=source["paths"]
            np.testing.assert_array_equal(source["code"],codes)
            np.testing.assert_array_equal(trace,paths[picks[:,1],np.arange(len(day))])
        with np.load(root/"e385_start_authority"/f"s{seed}"/("check_"+world+".npz")) as retained:
            previous=np.column_stack((value.features(arms["off"],starts),retained["authority"]))
        np.testing.assert_array_equal(first[active],previous[active])
        t=starts[active]
        after=paths[0,active,t,1:].astype(np.float32).astype(float)
        measured=after-previous[active,:2]
        np.testing.assert_array_equal(measured,change[active])
        pred,allowed=decide(previous[active],measured,learned)
        np.testing.assert_array_equal(pred,picks[active])
        np.testing.assert_array_equal(allowed,available[active])
        pi.publish(dest,day=day,member=member,code=codes,picks=picks,available=available,trace=trace)
        print(seed,world,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
