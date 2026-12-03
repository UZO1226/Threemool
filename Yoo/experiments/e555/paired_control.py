"""Select a 60-minute exception from paired historical outcomes at fixed final feedback."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e554 import paired

rp = paired.rp
PROJECT = "e555_paired_sixty_control"
METHODS = ("hold","air","guard")
WATER = np.array([0.,0.,.05])


def choose_direction(cost,volume,base,method):
    # Dimensions are world, direction, horizon and physical outcome.
    reference = cost[:,base:base+1]
    excess = (cost-reference)[...,0]*100/volume[:,None,:]
    air = np.round(excess.max(axis=(0,2)),10)
    allowed = np.ones(3,bool)
    if method=="guard":
        allowed = (cost[...,1:]<=np.maximum(reference[...,1:],WATER)+1e-9).all(axis=(0,2,3))
    assert allowed[base] and air[base]==0.
    order = [base,*[i for i in range(3) if i!=base]]
    return base if method=="hold" else min((i for i in order if allowed[i]),key=lambda i:air[i])


class Control:
    def __init__(self,method):
        self.method = method
        self.forecasts = []

    def __call__(self,histories,ctx,slot,ids,preferred,x,date,blocked):
        if slot==2:
            assert preferred%3==0
            return preferred,0,None
        baseline,n,last = rp.choose(histories,ctx,slot,ids,preferred,x,date,blocked)
        if slot!=1:
            return baseline,n,last
        directions = ids[::3]
        prior = baseline//3%3
        if not n:
            self.forecasts.append((date,np.nan,np.nan))
            return int(directions[prior]),n,last
        costs,volumes = [],[]
        for h in histories:
            menu = h.menu(*ctx)
            features = np.column_stack((h.data.features[1,menu[preferred],h.rows],h.extras(ctx[1]%2)))
            near = rp.neighbors(h,features,date,blocked,x)
            assert len(near)>0 and (h.data.day[near]+1<date).all()
            costs.append(h.data.delta[menu[directions][:,near],near].mean(1))
            volumes.append(h.data.neutral[near,:,0].mean(0))
        cost = np.stack(costs)
        self.forecasts.append((date,*(cost[:,2,1,0]-cost[:,1,1,0])))
        direction = choose_direction(cost,np.stack(volumes),prior,self.method)
        return int(directions[direction]),n,last


def run(root,seed,pilot):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    histories = [rp.history(root,seed,w,False) for w in rp.WORLDS]
    old = pd.read_csv(HERE.parent/"e545"/"decisions.csv").query("seed==@seed")
    pairs = pd.read_csv(root/paired.PROJECT/f"s{seed}"/"pairs.csv").query("last==0")
    metrics,decisions,counts,predictions = [],[],[],[]
    for stage in ("fit","check"):
        for method in METHODS:
            cells = []
            for w in rp.WORLDS:
                control = Control(method)
                cell = rp.evaluate(root,seed,stage,w,study,histories,control)
                d,menu,plans,log = cell
                group = pd.DataFrame(log)
                ref = old.query("stage==@stage and world==@w").set_index(["day","member"])
                keys = list(zip(group.day,group.member))
                np.testing.assert_array_equal(group.plan,ref.loc[keys,"plan"])
                supported = group.history>0
                assert (group.loc[supported,"at60"]%3==0).all()
                np.testing.assert_array_equal(group.at60,group.replan)
                if method=="hold":
                    np.testing.assert_array_equal(group.at60//3,ref.loc[keys,"at60"]//3)
                if method=="guard":
                    forecast = iter(control.forecasts)
                    truth = pairs.query("stage==@stage and world==@w").set_index(["day","member"])
                    for entry in group[supported].itertuples():
                        date,raw,refit = next(forecast)
                        assert str(date)==entry.day
                        endpoint = truth.loc[entry.day,entry.member]
                        predictions.append(dict(seed=seed,stage=stage,world=w,day=entry.day,member=entry.member,
                                delivered=endpoint.air15,actual=endpoint.air120,pred_raw=raw,pred_refit=refit))
                decisions.extend(dict(method=method,**v) for v in log)
                cells.append(cell)
            random,perms = rp.matched(cells)
            counts.extend(dict(seed=seed,stage=stage,method=method,**p) for p in perms)
            for w,(d,menu,plans,_),expected in zip(rp.WORLDS,cells,random):
                rows = np.arange(len(d.day))
                for name,cost in ((method,d.delta[menu[plans["replan"],rows],rows]),(method+"_matched",expected)):
                    metrics.extend(rp.metrics(d,cost,dict(seed=seed,stage=stage,world=w,method=name)))
            print(seed,stage,method,"paired historical decisions checked",flush=True)
        if pilot:
            return
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,table in (("metrics",metrics),("decisions",decisions),("matched",counts),("predictions",predictions)):
        pd.DataFrame(table).to_csv(dest/f"{name}.csv",index=False)


def check():
    costs = np.zeros((2,3,2,4))
    volume = np.full((2,2),100.)
    costs[:,2,:,0] = -2.
    assert choose_direction(costs,volume,1,"guard")==2
    costs[1,2,1,1] = 1.
    assert choose_direction(costs,volume,1,"guard")==1
    assert choose_direction(costs,volume,1,"air")==2
    costs[1,1,1,1] = 1.
    assert choose_direction(costs,volume,1,"guard")==2


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    check()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions","matched","predictions"):
            table = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                rp.policies.guard.six_conditions(table.rename(columns={"saving":"saving_pct"})).to_csv(HERE/"six_conditions.csv",index=False)
        from e555.accuracy import report
        report(a.root)
