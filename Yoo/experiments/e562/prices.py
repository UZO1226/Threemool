"""Choose guarded aeration doses using binding average constraints on mature dates."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e560 import components as info
from e557 import regression as reg

rp,pair = info.rp,info.pair
PROJECT = "e562_causal_period_prices"
METHODS = ("last","guarded","open")


def dual_weights(scores):
    n = len(scores)
    matrix = scores.reshape(n,-1).T
    result = linprog(np.r_[np.zeros(n),1.],A_ub=np.column_stack((matrix,-np.ones(len(matrix)))),
                     b_ub=np.zeros(len(matrix)),A_eq=[np.r_[np.ones(n),0.]],b_eq=[1.],
                     bounds=[(0.,None)]*n+[(None,None)],method="highs")
    assert result.success,result.message
    weights = -result.ineqlin.marginals
    assert weights.min()>=-1e-8
    np.testing.assert_allclose(weights.sum(),1.,rtol=0,atol=1e-7)
    np.testing.assert_allclose((weights@matrix).min(),result.fun,rtol=1e-8,atol=2e-7)
    np.testing.assert_allclose(np.max(matrix@result.x[:-1]),result.fun,rtol=1e-8,atol=2e-7)
    return weights.reshape(scores.shape[1:])


class Prices:
    def __init__(self,histories):
        self.histories = histories

    @lru_cache(maxsize=1024)
    def model(self,ctx,slot,ids,date,blocked):
        means,volumes,models = [],[],[]
        latest = np.datetime64("1900-01-01")
        for h in self.histories:
            menu = h.menu(*ctx)
            rows = np.flatnonzero((h.data.day+1<date)&~np.isin(h.data.day,blocked))
            days = h.data.day[rows]
            assert len(rows) and (days+1<date).all()
            latest = max(latest,days.max())
            routes = menu[np.array(ids)][:,rows].T
            values = h.data.delta[routes,rows[:,None]]
            _,inverse,counts = np.unique(days,return_inverse=True,return_counts=True)
            wt = 1/counts[inverse]
            means.append(np.average(values,axis=0,weights=wt))
            volumes.append(np.average(h.data.neutral[rows,:,0],axis=0,weights=wt))
            x = np.column_stack((h.data.features[slot,routes[:,0],rows],h.extras(ctx[1]%2)[rows]))
            fitted = reg.fit(x,values-values[:,:1],days)
            models.append((fitted,x.min(0),x.max(0)))
        volumes = np.stack(volumes)
        scores = rp.policies.seq.cal.scores(np.stack(means),volumes)
        return dual_weights(scores),models,volumes,latest

    def decide(self,ctx,slot,ids,prior,x,date,blocked,guarded):
        weights,models,volumes,latest = self.model(ctx,slot,tuple(ids),date,tuple(blocked))
        predictions = []
        for h,(fitted,lo,hi) in zip(self.histories,models):
            center,scale,intercept,slope = fitted
            effect = (intercept+((np.clip(x,lo,hi)-center)/scale)@slope).reshape(len(ids),2,4)
            menu = h.menu(*ctx)
            features = np.column_stack((h.data.features[slot,menu[ids[0]],h.rows],h.extras(ctx[1]%2)))
            near = rp.neighbors(h,features,date,blocked,x)
            anchors = h.data.delta[menu[ids[prior],near],near].mean(0)
            predictions.append(anchors+(effect-effect[prior]))
        costs = np.stack(predictions)
        scores = rp.policies.seq.cal.scores(costs,volumes)
        loss = np.round(np.sum(weights[None]*scores,axis=(1,2)),10)
        allowed = (costs[...,1:]<=np.maximum(costs[:,prior:prior+1,...,1:],pair.WATER)+1e-9).all(axis=(0,2,3))
        order = [prior,*[i for i in range(len(ids)) if i!=prior]]
        j = min((i for i in order if not guarded or allowed[i]),key=lambda i:loss[i])
        delta = costs[:,j]-costs[:,prior]
        meta = dict(changed=j!=prior,pred_air_rise=bool((delta[...,0]>1e-8).any()),
                    water_pass=bool(allowed[j]),allowed=int(allowed.sum()),
                    **dict(zip(("price_air","price_nh","price_do","price_mean"),weights.sum(0))))
        return int(ids[j]),latest,meta


class Controller:
    def __init__(self,prices,method):
        self.prices,self.method = prices,method
        self.reference = pair.Control("guard")
        self.log = []

    def __call__(self,h,ctx,slot,ids,preferred,x,date,blocked):
        if self.method=="last" and slot!=2:
            return self.reference(h,ctx,slot,ids,preferred,x,date,blocked)
        base,n,last = rp.choose(h,ctx,slot,ids,preferred,x,date,blocked)
        if not n or (slot==0 and len(ids)!=36):
            return base,n,last
        if slot==0:
            candidates = ids[::9]+base%9
            prior = base//9
        elif slot==1:
            candidates = ids[::3]
            prior = base//3%3
        else:
            candidates,prior = ids,0
        label,latest,meta = self.prices.decide(ctx,slot,candidates,prior,x,date,blocked,self.method!="open")
        self.log.append(dict(day=str(date),slot=slot,base=int(candidates[prior]),label=label,**meta))
        return label,n,max(latest,last)


def run(root,seed,pilot):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    hist = [rp.history(root,seed,w,False) for w in rp.WORLDS]
    prices = Prices(hist)
    records,logs,events,matched = [],[],[],[]
    prev = pd.read_csv(pair.HERE/"decisions.csv").query("seed==@seed and method=='guard'")
    for stage in ("fit","check"):
        for method in METHODS:
            cells = []
            for w in rp.WORLDS:
                policy = Controller(prices,method)
                cell = rp.evaluate(root,seed,stage,w,study,hist,policy)
                d,menu,plans,log = cell
                cells.append(cell)
                rec = pd.DataFrame(log)
                assert (rec.history>0).all()
                if method=="last":
                    ref = prev.query("stage==@stage and world==@w").set_index(["day","member"]).loc[list(zip(rec.day,rec.member))]
                    np.testing.assert_array_equal(rec.at60,ref.at60)
                positions = {(str(day),m):r for r,(day,m) in enumerate(zip(d.day,d.member))}
                saved = iter(policy.log)
                for entry in log:
                    r = positions[entry["day"],entry["member"]]
                    for slot in ((2,) if method=="last" else (0,1,2)):
                        v = next(saved)
                        assert v["slot"]==slot and v["day"]==entry["day"]
                        assert v["label"]==entry[("plan","at60","replan")[slot]]
                        chosen,base = menu[[v["label"],v["base"]],r]
                        delta = d.delta[chosen,r]-d.delta[base,r]
                        events.append(dict(seed=seed,stage=stage,world=w,method=method,member=entry["member"],**v,
                                      physical_change=d.flow[slot,chosen,r]-d.flow[slot,base,r],
                                      air95=delta[0,0],air120=delta[1,0],nh120=delta[1,1],do120=delta[1,2]))
                logs.extend(dict(method=method,**row) for row in log)
            shuffled,perms = rp.matched(cells)
            matched.extend(dict(seed=seed,stage=stage,method=method,**q) for q in perms)
            for w,(d,menu,plans,_),expected in zip(rp.WORLDS,cells,shuffled):
                rows = np.arange(len(d.day))
                for name,cost in ((method,d.delta[menu[plans["replan"],rows],rows]),(method+"_matched",expected)):
                    records.extend(rp.metrics(d,cost,dict(seed=seed,stage=stage,world=w,method=name)))
            print(seed,stage,method,"period prices and reached commands verified",flush=True)
        if pilot:
            return
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,table in (("metrics",records),("decisions",logs),("events",events),("matched",matched)):
        pd.DataFrame(table).to_csv(dest/f"{name}.csv",index=False)


def summarize_events(events):
    physical = abs(events.physical_change)>1e-8
    increase = (events[["air95","air120"]]>1e-8).any(axis=1)
    outcomes = events.assign(physical=physical,actual_air_rise=increase,
                             late_water_gain=increase&((events.nh120<0)|(events.do120<0)),
                             outside_local_water=~events.water_pass,decisions=1)
    group = outcomes.groupby(["seed","stage","world","method","slot"])
    totals = group[["decisions","changed","physical","pred_air_rise","actual_air_rise",
                    "late_water_gain","outside_local_water"]].sum()
    return totals.join(group[["price_air","price_nh","price_do","price_mean"]].mean()).reset_index()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions","events","matched"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            if name=="events":
                summarize_events(d).to_csv(HERE/"event_summary.csv",index=False)
                continue
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                rp.policies.guard.six_conditions(d.rename(columns={"saving":"saving_pct"})).to_csv(HERE/"six_conditions.csv",index=False)
