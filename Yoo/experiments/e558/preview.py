"""Separate known actuator volume from the uncertain downstream aeration response."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e557 import regression as reg

rp = reg.rp
PROJECT = "e558_guarded_command_preview"


def supply_features(flows):
    return np.stack((flows[...,1],flows[...,2]-flows[...,1],flows[...,0]-flows[...,1]),axis=-1)


def physical_effects(values,flows,slot,prior):
    effects = values.copy()
    effects[:, :, 0] += .25*(flows-flows[0])[:,None]
    if slot==2:
        for j in range(len(flows)):
            if flows[j]==flows[prior]:
                effects[j] = effects[prior]
            else:
                same = np.flatnonzero(flows==flows[j])
                effects[j] = effects[same[0]]
    return effects-effects[prior]


class Predictor(reg.Predictor):
    @lru_cache(maxsize=512)
    def model(self,w,ctx,slot,directions,date,blocked):
        h = self.histories[w]
        menu = h.menu(*ctx)
        rows = np.flatnonzero((h.data.day+1<date)&~np.isin(h.data.day,blocked))
        days = h.data.day[rows]
        assert len(rows) and (days+1<date).all()
        routes = menu[np.array(directions)][:,rows].T
        flows = h.data.flow[slot,routes,rows[:,None]]
        features = np.column_stack((h.data.features[slot,routes[:,0],rows],h.extras(ctx[1]%2)[rows],supply_features(flows)))
        costs = h.data.delta[routes,rows[:,None]]
        if slot==2:
            for j,k in ((0,1),(1,2),(0,2)):
                match = flows[:,j]==flows[:,k]
                np.testing.assert_allclose(costs[match,j],costs[match,k],rtol=0,atol=1e-8)
        paired = costs-costs[:,:1]
        paired[:,:,:,0] -= .25*(flows-flows[:,:1])[:,:,None]
        return reg.fit(features,paired,days),days.max()

    def predict(self,ctx,slot,directions,prior,x,date,blocked,flows):
        outputs = []
        for w,h in enumerate(self.histories):
            model,latest = self.model(w,ctx,slot,tuple(directions),date,tuple(blocked))
            center,scale,intercept,slope = model
            mean = intercept.reshape(3,2,4)
            query = np.r_[x,supply_features(flows)]
            regression = mean+(((query-center)/scale)@slope).reshape(3,2,4)
            menu = h.menu(*ctx)
            features = np.column_stack((h.data.features[slot,menu[directions[0]],h.rows],h.extras(ctx[1]%2)))
            near = rp.neighbors(h,features,date,blocked,x)
            local = h.data.delta[menu[directions][:,near],near].mean(1)
            reference = local[prior]
            outputs.append((reference+physical_effects(regression,flows,slot,prior),
                            reference+physical_effects(mean,flows,slot,prior),local,
                            h.data.neutral[near,:,0].mean(0),latest))
        ridge,mean,local,volume,dates = zip(*outputs)
        return np.stack(ridge),np.stack(mean),np.stack(local),np.stack(volume),max(dates)


class Controller(reg.Controller):
    def __init__(self,predictor,method):
        super().__init__(predictor,method)
        self.previews = []

    def choose_with_flows(self,histories,ctx,slot,ids,preferred,x,date,blocked,flows):
        self.previews.append((date,ctx,slot,preferred,tuple(x),tuple(flows)))
        return self(histories,ctx,slot,ids,preferred,x,date,blocked,flows)

    def verify_previews(self,n):
        count = 2*n
        assert len(self.previews)==2*count
        assert Counter(self.previews[:count])==Counter(self.previews[count:])


def collect(root):
    for name in ("metrics","decisions","forecasts","matched"):
        d = pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
        d.to_csv(HERE/f"{name}.csv",index=False)
        if name=="forecasts":
            keys = ["seed","stage","world","day","member","slot"]
            prev = pd.read_csv(reg.HERE/"forecasts.csv").set_index(keys).sort_index()
            now = d.set_index(keys).sort_index()
            np.testing.assert_array_equal(prev.index,now.index)
            for col in ("flow","air","nh","near_air","near_nh"):
                np.testing.assert_allclose(prev[col],now[col],rtol=0,atol=1e-8)
            reg.errors(d).to_csv(HERE/"accuracy.csv",index=False)
        if name=="metrics":
            d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            rp.policies.guard.six_conditions(d.rename(columns={"saving":"saving_pct"})).to_csv(HERE/"six_conditions.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        reg.run(a.root,a.seed,a.pilot,PROJECT,Predictor,Controller)
