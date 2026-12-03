"""Replace a measured historical prefix of each action contrast with a guarded forecast."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e459"))
import terminal

model, effect, direct = terminal.model, terminal.phases.effect, terminal.direct
PROJECT="e484_guarded_three_hour_cost"
STEPS={"quarter_hour":1,"one_hour":4,"three_hours":12}
ENDS=np.array([95,120])
RAW=Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")
CHEM=["S_NH","S_ND","X_ND","S_S","X_S"]


class Inlet:
    def __init__(self,root):
        online=RAW/"train_val_test_online_dataset.csv"
        dynamic=RAW/"train_val_test_dynamic_influent.csv"
        hashes=json.loads((root/"e30/prepared/data_manifest.json").read_text())["raw_sha256"]
        for source in (online,dynamic):
            assert hashlib.sha256(source.read_bytes()).hexdigest()==hashes[source.name]
        self.flow=pd.read_csv(online,sep="\t",usecols=["DATETIME","Q_inf"],parse_dates=["DATETIME"]).set_index("DATETIME").Q_inf
        df=pd.read_csv(dynamic,sep="\t",skiprows=[1],usecols=["Time",*CHEM])
        self.time=df.Time.to_numpy()
        self.chem=df[CHEM].to_numpy()
        assert np.all(np.diff(self.time)>0) and self.flow.index.is_unique
        self.seen={}

    def __call__(self,days,t,obs,exo):
        start=self.flow.index.get_indexer(pd.DatetimeIndex(days)+pd.Timedelta(minutes=12))
        assert (start>=0).all()
        grid=(start+t)*15./1440
        ix=np.searchsorted(self.time,grid,side="right")-1
        assert ((self.time[ix]<=grid)&(grid<self.time[ix+1])).all()
        np.testing.assert_allclose(self.flow.to_numpy()[start+t],exo[:,0],rtol=1e-7,atol=1e-6)
        for j in range(len(CHEM)):
            interp=np.interp(grid,self.time,self.chem[:,j])
            np.testing.assert_allclose(exo[:,4+j],interp,rtol=1e-6,atol=1e-6)
        state,values=obs.copy(),exo.copy()
        values[:,4:9]=self.chem[ix]
        state[:,9]=values[:,4]/50
        for day,i,g in zip(days,ix,grid):
            self.seen[str(day),t]=dict(day=str(day),step=t,grid=g,source_time=self.time[i],
                                       **dict(zip(CHEM,self.chem[i])))
        return state,values


def aggregate(points,start):
    # points has rows, schedules, forecast slots, and four unnormalized cost components.
    clock=np.asarray(start)[:,None]+np.arange(points.shape[2])
    costs=[]
    for end in ENDS:
        v=np.where(clock[:,None,:,None]<end,points,0.).sum(2)
        v[...,3]/=end
        costs.append(v)
    return np.stack(costs,axis=2)


def build(case):
    bank=model.build(case)
    active=np.flatnonzero(case.code)
    t=14+6*((case.code[active]-1)//3)
    sample=direct.extract(case)
    d=sample.outcomes[active]-sample.neutral[active,None]
    total=d-d[:,:1]
    slot=t[:,None]+np.arange(12)
    assert (slot<case.paths.shape[2]).all()
    traces=np.stack([case.paths[m,active[:,None],slot] for m in direct.IDS],axis=1)
    air,nh,do=np.moveaxis(traces,-1,0)
    step=np.stack((air*.25,15.*(nh>4),15.*(do>2),nh),axis=-1)
    bank.tail={}
    for horizon in STEPS.values():
        costs=aggregate(step[:,:,:horizon],t)
        delta=costs-costs[:,:1]
        # Recompute the remaining contribution directly from raw endpoint traces.
        tails=[]
        for end in ENDS:
            vals=[]
            time=np.arange(end)
            for m in direct.IDS:
                trace=case.paths[m,active,:end]
                a,n,o=np.moveaxis(trace,-1,0)
                physical=np.stack((a*.25,15.*(n>4),15.*(o>2),n/end),axis=-1)
                vals.append(np.where(time[None,:,None]>=t[:,None,None]+horizon,physical,0.).sum(1))
            v=np.stack(vals,axis=1)
            tails.append(v-v[:,:1])
        bank.tail[horizon]=np.stack(tails,axis=2)
        np.testing.assert_allclose(delta+bank.tail[horizon],total,rtol=0,atol=1e-8)
    return bank


def choose(banks,eligible,query,immediate,method,projection=None):
    if not all(len(k) for k in eligible):
        return 0,None
    size=STEPS[method]
    projected=immediate[model.FIRST] if projection is None else aggregate(projection[None], [int(query[0,6])])[0]
    if projection is not None:
        first=aggregate(projection[None,:,:1],[int(query[0,6])])[0]
        np.testing.assert_allclose(first,immediate[model.FIRST],rtol=0,atol=1e-8)
    delta=projected-projected[:1]
    scores,forecasts=[],[]
    for bank,keep in zip(banks,eligible):
        anchored,volume=effect.estimate(bank,keep,query,immediate,"anchored")
        d=np.empty_like(anchored)
        for bit in (0,1):
            rows=model.neighbors_for(bank,keep,query,bit,10)
            same=model.FIRST==bit
            d[same]=anchored[0]+bank.tail[size][rows].mean(0)[same]+delta[same]
        np.testing.assert_array_equal(d[0],anchored[0])
        if size==1:
            np.testing.assert_allclose(d,anchored,rtol=0,atol=1e-8)
            d=anchored
        forecasts.append(d)
        val=d.copy()
        val[...,0]*=100/volume
        scores.append((val-terminal.stable.LIMIT)/terminal.stable.UNIT)
    _,(k,)=direct.best_index(np.concatenate(scores,axis=1))
    return int(direct.IDS[k]),forecasts


class Runner:
    def __init__(self,root):
        self.inlet=Inlet(root)

    def live(self,study,case,stage,world,dyn,banks,method,selector):
        size=STEPS[method]
        project=partial(terminal.project,cost_steps=size) if size>1 else None
        return model.live(study,case,stage,world,dyn,banks,method,selector=choose,
                          release_projection=project,forecast_input=self.inlet)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.seed is None:
        for name in ("metrics","readings","cost_error"):
            parts=[pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv").assign(seed=s) for s in range(10,15)]
            table=pd.concat(parts,ignore_index=True)
            if name=="cost_error":
                table=table.groupby(["seed","method","stage","world","end"])[["air","nh","do","mean_nh4","air_contrast_mae"]].mean().reset_index()
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                table.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    else:
        policy=Runner(args.root)
        terminal.shrink.run(args.root,args.seed,args.smoke,build=build,project_name=PROJECT,
                            methods=tuple(STEPS),audit_baseline=True,live=policy.live)
        if not args.smoke:
            pd.DataFrame(policy.inlet.seen.values()).to_csv(args.root/PROJECT/f"s{args.seed}"/"readings.csv",index=False)
