"""Replay the two permission bits from contemporaneous physical observations."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e369"))
from timed import pi
import permission as exp


def run(root,seed):
    rules=pd.read_csv(HERE/"rules.csv",float_precision="round_trip").query("seed==@seed and method=='separate'")
    archived=pd.read_csv(HERE/"decisions.csv").query("seed==@seed and method=='separate'")
    study=pi.HistoricalStudy(seed,root/"e379_permission_replay")
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in pi.WORLDS:
                day,member,code,arms=exp.directions.load(root,seed,stage,world)
                np.testing.assert_array_equal(day,np.repeat(dates,5))
                weeks=pd.DatetimeIndex(day).to_period("W").astype(str) if stage=="fit" else ["all"]*len(day)
                thresholds=rules[rules.stage==stage].set_index("fold").loc[weeks,["nh4","max_do"]].to_numpy()
                start=np.where(code>0,6*((code-1)//3)+12,120)
                opened=np.zeros(len(day),int)
                selected=np.zeros(len(day),int)
                def act(t,obs,history,base,goal,candidate,available):
                    first=start==t
                    if first.any():
                        current=obs[first]
                        cut=current[:,0]<=thresholds[first,0]
                        up=current[:,2:5].max(axis=1)<=thresholds[first,1]
                        selected[first]=cut.astype(int)+2*up.astype(int)
                        opened[first]+=1
                    return ((t>=start)&(t<start+6)&
                            ((((selected&1)>0)&(candidate<base))|(((selected&2)>0)&(candidate>base))))
                trace,_=pi.simulate(study,world,dates,code,"both",initial_pulse=False,recovery_switch=act)
                np.testing.assert_array_equal(opened,(code>0).astype(int))
                records=archived[(archived.stage==stage)&(archived.world==world)].set_index(["day","member"])
                expected=records.loc[list(zip(day,member)),"action"].to_numpy()
                np.testing.assert_array_equal(np.asarray(exp.NAMES)[selected],expected)
                exact=np.stack([arms[name][i] for i,name in enumerate(expected)])
                np.testing.assert_array_equal(trace,exact)
                dest=study.out/stage/world/"live.npz"
                dest.parent.mkdir(parents=True,exist_ok=True)
                pi.publish(dest,day=day,member=member,action=selected,trace=trace)
                print(seed,stage,world,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
