"""Separate suffix selection and scoring on disjoint historical week blocks."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e545 import replan as rp

PROJECT = "e547_split_suffix_scores"
WEEK0 = np.datetime64("1970-01-05","D")


def split_choice(cost,volume,cross):
    scores = rp.policies.seq.cal.scores
    best = rp.policies.fb.prior.direct.best_index
    choices = np.empty((2,4),int)
    for fold in range(2):
        normalized = scores(cost[fold],volume[fold])
        for arm in range(4):
            j = 9*arm
            _,(idx,) = best(normalized[j:j+9])
            choices[fold,arm] = j+idx
    # The world/endpoint-specific physical costs stay paired with their evaluator fold.
    value = np.mean([cost[f][:,choices[1-f if cross else f]] for f in range(2)],axis=0)
    _,(arm,) = best(scores(value,volume.mean(0)))
    return int(arm)


class Selector:
    def __init__(self,cross):
        self.cross = cross
        self.cache = {}

    def __call__(self,histories,ctx,slot,ids,preferred,x,date,blocked):
        if slot!=0 or len(ids)!=36:
            return rp.choose(histories,ctx,slot,ids,preferred,x,date,blocked)
        key = ctx,tuple(x),date,tuple(blocked)
        if key in self.cache:
            return self.cache[key][0]
        original,n,last = rp.choose(histories,ctx,slot,ids,preferred,x,date,blocked)
        cost = np.empty((2,2,36,2,4))
        volume = np.empty((2,2,2))
        dates = [set(),set()]
        complete = True
        for w,h in enumerate(histories):
            menu = h.menu(*ctx)
            features = np.column_stack((h.data.features[0,menu[0],h.rows],h.extras(ctx[1]%2)))
            days = (h.data.day-WEEK0).astype(int)
            for fold in range(2):
                omit = (days%7==6)|((days//7)%2!=fold)
                near = rp.neighbors(h,features,date,np.union1d(blocked,h.data.day[omit]),x)
                if not len(near):
                    complete = False
                    continue
                dates[fold].update(h.data.day[near])
                cost[fold,w] = h.data.delta[menu[:,near],near].mean(1)
                volume[fold,w] = h.data.neutral[near,:,0].mean(0)
        assert not ({day+shift for day in dates[0] for shift in (-1,0,1)} & dates[1])
        result = original,n,last
        if complete:
            arm = split_choice(cost,volume,self.cross)
            idx = rp.OPTIONS[9*arm:9*arm+9]
            result = rp.choose(histories,ctx,0,idx,9*arm,x,date,blocked)
            result = result[0],result[1],max(result[2],max(dates[0]),max(dates[1]))
            assert result[0]//9==arm and result[2]+1<date
        self.cache[key] = result,complete
        return result


def run(root,seed,pilot):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    hist = [rp.history(root,seed,w,False) for w in rp.WORLDS]
    records,logs,counts = [],[],[]
    old = pd.read_csv(HERE.parent/"e545"/"decisions.csv").query("seed==@seed")
    for stage in ("fit","check"):
        cells_by_method = {}
        for name,cross in (("same",False),("cross",True)):
            select = Selector(cross)
            cells = [rp.evaluate(root,seed,stage,w,study,hist,select) for w in rp.WORLDS]
            cells_by_method[name] = cells
            random,perms = rp.matched(cells)
            counts.extend(dict(seed=seed,stage=stage,method=name,**p) for p in perms)
            for world,cell,expected in zip(rp.WORLDS,cells,random):
                data,menu,plans,log = cell
                r = np.arange(len(data.day))
                rec = pd.DataFrame(log)
                base = old.query("stage==@stage and world==@world").set_index(["day","member"])
                np.testing.assert_array_equal(rec.first_only,base.loc[list(zip(rec.day,rec.member)),"first_only"])
                logs.extend(dict(method=name,**line) for line in log)
                for method,cost in ((name,data.delta[menu[plans["replan"],r],r]),(name+"_matched",expected)):
                    records.extend(rp.metrics(data,cost,dict(seed=seed,stage=stage,world=world,method=method)))
            print(seed,stage,name,"cross-date checks",sum(v[1] for v in select.cache.values()),"/",len(select.cache),flush=True)
            counts.append(dict(seed=seed,stage=stage,method=name,day="summary",
                               eligible_inputs=sum(v[1] for v in select.cache.values()),all_inputs=len(select.cache)))
        for a,b in zip(cells_by_method["same"],cells_by_method["cross"]):
            np.testing.assert_array_equal(a[1],b[1])
            same = a[2]["plan"]//9==b[2]["plan"]//9
            for k in ("plan","replan"):
                np.testing.assert_array_equal(a[2][k][same],b[2][k][same])
        if pilot:
            return
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in (("metrics",records),("decisions",logs),("matched",counts)):
        pd.DataFrame(rows).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    # Independent scoring reduces to the same evaluation when the two estimates agree.
    t=np.random.default_rng(0).normal(size=(2,36,2,4))
    cost=np.stack([t,t])
    volume=np.ones((2,2,2))*100
    assert split_choice(cost,volume,True)==split_choice(cost,volume,False)
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions","matched"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                rp.policies.guard.six_conditions(d.rename(columns={"saving":"saving_pct"})).to_csv(HERE/"six_conditions.csv",index=False)
