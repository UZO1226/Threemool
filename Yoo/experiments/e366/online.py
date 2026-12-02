"""Replay the learned switch in closed loop with only pre-command information."""
import argparse
import fcntl
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import authority_rule as experiment

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("bounded_pi",HERE.parent/"e358/feedback.py")
pi=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)
PROJECT="e366_online_recovery_switch"


class Switch:
    def __init__(self,codes,days,rules,stage):
        self.end=np.where(codes>0,6*((codes-1)//3)+12,120)
        self.on=np.zeros(len(codes),bool)
        self.seen=np.zeros(len(codes),int)
        self.sensors=np.full((len(codes),8),np.nan)
        folds=pd.DatetimeIndex(days).to_period("W").astype(str) if stage=="fit" else ["all"]*len(days)
        self.rules=[rules.loc[k] for k in folds]

    def __call__(self,t,obs,history,base,goal,candidate,eligible):
        rows=np.flatnonzero(self.end==t)
        if len(rows):
            current=np.column_stack((obs[rows,0],obs[rows,2:5].max(axis=1))).astype(float)
            earlier=history[-7][rows,1:].astype(np.float32).astype(float)
            volume=.25*np.stack([h[rows,0] for h in history[-6:]]).sum(axis=0)
            change=np.where(eligible[rows],candidate[rows]-base[rows],0.)
            self.sensors[rows]=np.column_stack((current,current-earlier,volume,base[rows],goal[rows]-base[rows],change))
            for i in rows:
                rule=self.rules[i]
                if rule.feature=="constant":
                    self.on[i]=rule.low_on
                else:
                    value=self.sensors[i,experiment.FEATURES.index(rule.feature)]
                    self.on[i]=(value<=rule.threshold)==rule.low_on
            self.seen[rows]+=1
        return self.on


def run(root,seed):
    rules=pd.read_csv(HERE/"rules.csv",float_precision="round_trip").query("seed==@seed")
    decisions=pd.read_csv(HERE/"decisions.csv").query("seed==@seed")
    study=pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            reference=experiment.load(root,seed,stage)
            dates=study.dates[stage]
            for w,world in enumerate(experiment.s.WORLDS):
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"interleaved.npz") as f:
                    day,codes,member=(f[k] for k in ("day","code","member"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                callback=Switch(codes,day,rules.query("stage==@stage").set_index("fold"),stage)
                trace,_=pi.simulate(study,world,dates,codes,"both",initial_pulse=False,recovery_switch=callback)
                # Offline decisions, features and branch outcomes are used only after the rollout.
                target=decisions.query("stage==@stage and world==@world").set_index(["day","member"])
                expected=target.loc[list(zip(day,member)),"on"].to_numpy(bool)
                active=codes>0
                np.testing.assert_array_equal(callback.seen,active.astype(int))
                np.testing.assert_array_equal(callback.on,expected)
                np.testing.assert_allclose(callback.sensors[active],reference.x[w,active],rtol=0,atol=1e-9)
                expected_trace=reference.paths[w,expected.astype(int),np.arange(len(day))]
                np.testing.assert_array_equal(trace,expected_trace)
                dest=root/PROJECT/cell/"switch.npz"
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():
                    with np.load(dest) as f:
                        np.testing.assert_array_equal(f["trace"],trace)
                        np.testing.assert_array_equal(f["on"],expected)
                else:
                    pi.publish(dest,day=day,member=member,code=codes,on=callback.on,trace=trace,
                               sensors=callback.sensors)
                print(seed,stage,world,"online verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int,choices=range(10,15))
    args=parser.parse_args()
    run(args.root,args.seed)
