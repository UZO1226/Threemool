"""Apply the 83-day guarded ranker using only measurements available at the trial."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rank_authority import training_authority, ranking
from authority import pi

value=ranking.value
HERE=Path(__file__).resolve().parent


def run(root,seed):
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
        dates=f["training_days"][:-1]
    x,y,scale,use=value.training(root,seed,dates)
    extra,escale=training_authority(root,seed,dates)
    gain,admissible,_=ranking.weighted.training_scores(root,seed,dates)
    w,_,_=ranking.weighted.prices(gain,admissible)
    active_train=[]
    for day in dates:
        with np.load(root/"e380_action_values"/f"s{seed}"/"raw"/(day+".npz")) as f:
            active_train.extend(f["code"]>0)
    target=gain[np.asarray(active_train)]@w
    vec=np.concatenate((x,extra/escale),axis=-1)
    center=vec.mean(axis=(0,1,2))
    models=ranking.fit_pairs(vec-center,target,True)
    study=pi.HistoricalStudy(seed,root/"e385_online")
    saved=pd.read_csv(HERE/"decisions.csv").query("seed==@seed and sample=='83_days' and method=='guarded'")
    for world in value.WORLDS:
        day,member,codes,arms=value.directions.load(root,seed,"check",world)
        starts=np.where(codes,6*((codes-1)//3)+12,120)
        picks=np.zeros(len(day),int)
        count=np.zeros(len(day),int)
        def switch(t,obs,history,base_flow,goal,candidate,available):
            rows=np.flatnonzero(starts==t)
            if len(rows):
                past=history[t-7][rows,1:].astype(np.float32).astype(float)
                current=np.column_stack((obs[rows,0],obs[rows,2:5].max(axis=1))).astype(float)
                air=np.stack([h[rows,0] for h in history[t-6:t]],axis=1).sum(1)*.25
                features=np.column_stack((current,current-past,air,np.full(len(rows),t)))
                move=np.where(available[rows],candidate[rows]-base_flow[rows],0.)
                extra=np.column_stack((base_flow[rows],goal[rows]-base_flow[rows],move))
                query=features[:,use]/scale[use]
                inputs=np.column_stack((query,extra/escale))-center
                wins=np.column_stack([np.full(len(rows),m) if isinstance(m,bool) else m.predict(inputs) for m in models])
                for j,i in enumerate(rows):
                    pred=np.stack([value.estimate(ox,oy,query[j],True) for ox,oy in zip(x,y)])
                    ok=((pred-pred[:,0:1])[...,1:]<=[0.,0.,.05]).all(axis=(0,2,3))
                    picks[i]=ranking.vote(wins[j],ok)[0]
                count[rows]+=1
            return (t>=starts)&(t<starts+6)&((((picks&1)>0)&(candidate<base_flow))|(((picks&2)>0)&(candidate>base_flow)))
        trace,_=pi.simulate(study,world,study.dates["check"],codes,"both",initial_pulse=False,recovery_switch=switch)
        active=codes>0
        np.testing.assert_array_equal(count,active.astype(int))
        look=list(zip(day[active],member[active]))
        expected=saved[saved.world==world].set_index(["day","member"]).loc[look,"choice"]
        np.testing.assert_array_equal(np.asarray(value.NAMES)[picks[active]],expected)
        np.testing.assert_array_equal(trace,np.stack([arms[value.NAMES[a]][i] for i,a in enumerate(picks)]))
        pi.publish(study.out/(world+".npz"),day=day,member=member,trace=trace,choice=picks)
        print(seed,world,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
