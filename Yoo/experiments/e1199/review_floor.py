"""Separate the minimum sampled air from the penalty of meeting the water ceilings."""
import numpy as np
import pandas as pd
from water_budget import ROOT, dates
from daily_air import support

meter=pd.read_csv("../e139/replay.csv").set_index(["prefix","day"])
with np.load(ROOT/"e1199/solutions.npz") as sol:
    for p in (108,148):
        days,keep=dates(p)
        with np.load(ROOT/f"e1181/prefix{p}.npz") as z:
            x=z["daily"][:,[0,2]][:,:,:,keep].transpose(0,3,1,2,4)
        common=sol[f"p{p}_common"]
        opt=sol[f"p{p}_outcome"]
        cap=sol[f"p{p}_origin"]
        for s,d in zip(*np.where(~np.isfinite(opt[:,:,1,0]))):
            print("miss",days[keep][d],s+10,cap[s,d,1:])
        days=days[keep][common]
        print(p,"record",meter.loc[[(p,d) for d in days]].air_m3.mean())
        x,opt,cap=x[:,common],opt[:,common],cap[:,common]
        floor=x[...,0].min(-1)
        at=np.abs(opt[...,0]-floor)<=1e-6*floor
        print("floor counts B/R",at.sum((0,1)),"of",at.shape[0]*at.shape[1],"mean min air",floor.mean((0,1)))
        rf=at[:,:,1]
        print("R floor quality,ceilings",opt[:,:,1,1:][rf].mean(0),cap[:,:,1:][rf].mean(0),
              "R argmin is .8",np.mean(x[:,:,1,:,0].argmin(-1)==0))
        for name,mask in [("both",at.all(2)),("only R at floor",rf & ~at[:,:,0]),("R above floor",~rf)]:
            v=opt[...,0][mask]
            if len(v): print(name,len(v),100*(1-v[:,1].sum()/v[:,0].sum()))
        print("seed rates",100*(1-opt[:,:,1,0].sum(1)/opt[:,:,0,0].sum(1)))
        print("water R-B point and day-only bounds")
        diff=(opt[:,:,1,1:]-opt[:,:,0,1:]).mean(0)
        for w in (support.stats.weights(days),support.stats.weights(sol[f"p{p}_days"])[:,common]):
            delta=(w@diff)/w.sum(1,keepdims=True)
            print(delta[0],np.percentile(delta[1:],[2.5,97.5],axis=0))
