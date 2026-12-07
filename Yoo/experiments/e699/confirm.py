"""Evaluate a single causal veto using fully replayed retain and abstain trajectories."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e698"))
from online import PROJECT, LIMITS
from joint_four import LIMIT, ENDS
from verify_training import endpoints


def load_pair(root,seed,stage,world):
    suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
    with np.load(root/"e690_earlier_supply_pairs"/suffix) as f:
        off = endpoints(f["off"])
    with np.load(root/"e693_return_flow_limit"/suffix) as f:
        dates, members, anchor = (f[k] for k in ("day","member","request"))
    with np.load(root/PROJECT/suffix) as f:
        np.testing.assert_array_equal(f["day"],dates)
        np.testing.assert_array_equal(f["member"],members)
        lead,meter = f["lead"],f["lead_meter"]
    act = meter[:,:,2].astype(bool)
    np.testing.assert_array_equal(anchor[~np.maximum.accumulate(act,axis=1)],lead[~np.maximum.accumulate(act,axis=1)])
    costs = np.stack([endpoints(anchor)-off,endpoints(lead)-off],axis=1)
    costs[:,:,:,0] *= 100 / off[:,:,0].mean(axis=0)
    return dates,members,costs,anchor,act,meter


def run(root,pilot):
    metrics,events = [],[]
    old = pd.read_csv(HERE.parent/"e698/metrics.csv").set_index(["seed","stage","world","mode","end"])
    for seed in ([11] if pilot else range(10,15)):
        for stage in (("fit",) if pilot else ("fit","check")):
            for world in ("raw","refit"):
                days,members,costs,anchor,act,meter = load_pair(root,seed,stage,world)
                n = len(days)
                keep = np.zeros(n,bool)
                side = np.zeros(n,int)
                state = anchor[:,:,1:].astype(np.float32).astype(float)
                for i,t in zip(*np.where(act)):
                    assert t>=3 and side[i]==0
                    now = state[i,t-1]
                    def risk_sign(lookback):
                        a,b = now + 4/lookback*(now-state[i,t-1-lookback]) > LIMITS
                        return int(a)-int(b)
                    side[i] = risk_sign(1)
                    assert side[i] == meter[i,t,1] != 0
                    keep[i] = side[i]==risk_sign(2)
                    events.append(dict(seed=seed,stage=stage,world=world,day=days[i],member=members[i],
                                       t=t,direction=side[i],keep=keep[i]))
                weight = pd.Series(keep.astype(float)).groupby([days,side]).transform("mean").to_numpy()
                for _,g in pd.DataFrame(dict(day=days,side=side,p=weight,keep=keep)).groupby(["day","side"]):
                    assert abs(g.p.sum()-g.keep.sum())<1e-9
                for mode,w in (("anchor",np.zeros(n)),("lead",act.any(axis=1)),("confirm",keep),("matched",weight)):
                    v = ((1-w[:,None,None])*costs[:,0]+w[:,None,None]*costs[:,1]).mean(axis=0)
                    if mode=="confirm":
                        np.testing.assert_allclose(v,costs[np.arange(n),keep.astype(int)].mean(axis=0),rtol=0,atol=1e-9)
                    for end,row in zip(ENDS,v):
                        air,nh,do,avg = row
                        if mode in ("lead","anchor"):
                            prev = old.loc[seed,stage,world,mode,end]
                            np.testing.assert_allclose([-air,nh,do,avg],prev[["saving","nh","do","mean_nh"]].to_numpy(float),rtol=0,atol=1e-8)
                        metrics.append(dict(seed=seed,stage=stage,world=world,mode=mode,end=end,saving=-air,
                                            nh=nh,do=do,mean_nh=avg,passed=(row<=LIMIT+1e-9).all()))
    m,e = pd.DataFrame(metrics),pd.DataFrame(events)
    flags = m.groupby(["mode","seed","stage"]).passed.all().unstack("stage")
    print("retained",int(e.keep.sum()),"of",len(e),flush=True)
    if not pilot:
        flags["both"] = flags.fit & flags.check
        for name,data in (("metrics",m),("events",e),("by_seed",flags.reset_index())):
            data.to_csv(HERE/f"{name}.csv",index=False)
        print(m[m.end==120].groupby(["mode","stage"])[["saving","nh","do","passed"]].mean())
        print(flags.groupby("mode").sum())

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
