"""Apply both switches as their observations arrive and audit the resulting trajectory."""
import argparse
import fcntl
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import sequential as experiment

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("live_start",HERE.parent/"e366/online.py")
live=importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)
pi=live.pi
PROJECT="e371_sequential_replay"


class Controller:
    def __init__(self,codes,days,rules,stage):
        start=rules.rename(columns={"start_variable":"feature","start_cut":"threshold","start_low":"low_on"})
        self.first=live.Switch(codes,days,start,stage)
        self.continued=np.zeros(len(days),bool)
        self.checked=np.zeros(len(days),int)
        self.response=np.full((len(days),len(experiment.REACTIONS)),np.nan)
        self.base=np.full((len(days),120),np.nan)

    def __call__(self,t,obs,history,base,goal,candidate,eligible):
        self.base[:,t]=base
        began=self.first(t,obs,history,base,goal,candidate,eligible)
        finish=self.first.end+6
        rows=np.flatnonzero(began & (t==finish))
        if len(rows):
            now=obs[rows][:,[0,2,3,4]].astype(float)
            state=np.column_stack((now[:,0],now[:,1:].max(axis=1)))
            delivered=np.stack([step[rows,0] for step in history[-6:]],axis=1)
            correction=delivered-self.base[rows,t-6:t]
            self.response[rows]=np.column_stack((state,state-self.first.sensors[rows,:2],
                delivered.sum(1)*.25,correction.sum(1)*.25))
            for i in rows:
                r=self.first.rules[i]
                if r.continue_variable=="constant":
                    self.continued[i]=r.continue_low
                else:
                    value=self.response[i,experiment.REACTIONS.index(r.continue_variable)]
                    self.continued[i]=(value<=r.continue_cut)==r.continue_low
            self.checked[rows]+=1
        return began & ((t<finish)|self.continued)


def run(root,seed,*,study_folder=HERE,project=PROJECT):
    rules=pd.read_csv(study_folder/"rules.csv",float_precision="round_trip").query("seed==@seed")
    expected=pd.read_csv(study_folder/"decisions.csv").query("seed==@seed")
    study=pi.HistoricalStudy(seed,root/project)
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            ref=experiment.load(root,seed,stage)
            for w,world in enumerate(experiment.s.WORLDS):
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"interleaved.npz") as f:
                    day,member,code=(f[k] for k in ("day","member","code"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                controller=Controller(code,day,rules.query("stage==@stage").set_index("fold"),stage)
                trace,_=pi.simulate(study,world,dates,code,"both",initial_pulse=False,recovery_switch=controller)
                actual=controller.first.on.astype(int)+controller.continued.astype(int)
                wanted=expected.query("stage==@stage and world==@world").set_index(["day","member"]).loc[
                    list(zip(day,member)),"action"].to_numpy(int)
                np.testing.assert_array_equal(actual,wanted)
                np.testing.assert_array_equal(controller.first.seen,(code>0).astype(int))
                np.testing.assert_array_equal(controller.checked,(actual>0).astype(int))
                assert np.isnan(controller.response[actual==0]).all()
                np.testing.assert_allclose(controller.response[actual>0],ref.reaction[w,actual>0],atol=1e-9,rtol=0)
                np.testing.assert_allclose(controller.first.sensors[code>0],ref.base.x[w,code>0],atol=1e-9,rtol=0)
                reference=np.where(actual[:,None,None]==2,ref.base.paths[w,1],
                                   np.where(actual[:,None,None]==1,ref.timed[w],ref.base.paths[w,0]))
                np.testing.assert_array_equal(trace,reference)
                path=root/project/cell/"live.npz"
                path.parent.mkdir(exist_ok=True,parents=True)
                data=dict(day=day,member=member,code=code,trace=trace,action=actual,response=controller.response)
                if path.exists():
                    with np.load(path) as f:
                        for key,v in data.items():
                            np.testing.assert_array_equal(f[key],v)
                else:
                    pi.publish(path,**data)
                print(seed,stage,world,"verified",np.bincount(actual,minlength=3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int,choices=range(10,15))
    args=parser.parse_args()
    run(args.root,args.seed)
