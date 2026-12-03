"""Value each 60-minute command using its historically executable 75-minute policy."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e550 import regret

rp = regret.rp
PROJECT = "e552_executed_last_command"
METHODS = ("late", "both")


class Continuation:
    def __init__(self, histories):
        self.histories = histories
        self.last = regret.Controller("late", [])

    @lru_cache(maxsize=None)
    def historical(self, ctx, world, row, preferred, blocked_dates):
        h = self.histories[world]
        menu = h.menu(*ctx)
        ids = rp.OPTIONS[3*(preferred//3):3*(preferred//3)+3]
        reached = h.data.features[2,menu[preferred,row],row]
        np.testing.assert_array_equal(h.data.features[2,menu[ids,row],row],
                                      np.broadcast_to(reached,(len(ids),len(reached))))
        x = np.r_[reached,h.extras(ctx[1]%2)[row]]
        date = h.data.day[row]
        label,n,latest = self.last(self.histories,ctx,2,ids,preferred,x,date,np.array(blocked_dates))
        assert label in ids and ((n and latest+1<date) or (not n and label==preferred))
        return h.data.delta[menu[label,row],row]

    def at60(self,ctx,ids,preferred,x,date,blocked):
        base,n,latest = rp.choose(self.histories,ctx,1,ids,preferred,x,date,blocked)
        if not n:
            return base,n,latest
        # The same three provisional plans will be used online and on the replayed donors.
        groups = list(dict.fromkeys([base//3,*list(ids[::3]//3)]))
        plans = []
        for group in groups:
            subset = ids[ids//3==group]
            default = base if base in subset else int(subset[0])
            plan,_,_ = rp.choose(self.histories,ctx,1,subset,default,x,date,blocked)
            plans.append(plan)
        losses,bills = [],[]
        for world,h in enumerate(self.histories):
            menu = h.menu(*ctx)
            reached = np.column_stack((h.data.features[1,menu[preferred],h.rows],h.extras(ctx[1]%2)))
            near = rp.neighbors(h,reached,date,blocked,x)
            costs = np.array([[self.historical(ctx,world,int(r),p,tuple(blocked)) for r in near] for p in plans])
            labels = np.array(plans)
            loss,bill = regret.attained(costs,h.data.neutral[near,:,0],labels,labels[:,None])
            losses.append(loss)
            bills.append(bill)
        risk = np.round(np.max(losses,axis=0),10)
        air = np.round(np.max(bills,axis=0),10)
        best = min(range(len(plans)),key=lambda i:(risk[i],air[i],i))
        return plans[best],n,latest


def run(root,seed,pilot):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    histories = [rp.history(root,seed,w,False) for w in rp.WORLDS]
    future = Continuation(histories)
    estimators = [regret.splits.Selector(cross) for cross in (False,True)]
    old = pd.read_csv(HERE.parent/"e550"/"decisions.csv").query("seed==@seed")
    metrics,logs,counts = [],[],[]
    for stage in ("fit","check"):
        for method in METHODS:
            original = regret.Controller(method,estimators)
            def select(h,ctx,slot,ids,pref,x,date,blocked):
                if slot==1:
                    return future.at60(ctx,ids,pref,x,date,blocked)
                return original(h,ctx,slot,ids,pref,x,date,blocked)
            cells = [rp.evaluate(root,seed,stage,w,study,histories,select) for w in rp.WORLDS]
            expected,perms = rp.matched(cells)
            counts.extend(dict(seed=seed,stage=stage,method=method,**p) for p in perms)
            for world,(d,menu,plans,log),cost in zip(rp.WORLDS,cells,expected):
                cur = pd.DataFrame(log).set_index(["day","member"]).sort_index()
                ref = old.query("stage==@stage and method==@method and world==@world").set_index(["day","member"]).sort_index()
                np.testing.assert_array_equal(cur.index,ref.index)
                np.testing.assert_array_equal(cur.plan,ref.plan)
                same = cur.at60==ref.at60
                np.testing.assert_array_equal(cur.replan[same],ref.replan[same])
                logs.extend(dict(method=method,**p) for p in log)
                rows = np.arange(len(d.day))
                for name,effect in ((method,d.delta[menu[plans["replan"],rows],rows]),(method+"_matched",cost)):
                    metrics.extend(rp.metrics(d,effect,dict(seed=seed,stage=stage,world=world,method=name)))
            print(seed,stage,method,"verified",flush=True)
            if pilot:
                return
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,records in (("metrics",metrics),("decisions",logs),("matched",counts)):
        pd.DataFrame(records).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions","matched"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                rp.policies.guard.six_conditions(d.rename(columns={"saving":"saving_pct"})).to_csv(HERE/"six_conditions.csv",index=False)
