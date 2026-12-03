"""Predict paired terminal costs on mature dates at the two reached decision states."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e555 import paired_control as pair
from e520.suffix import fit

rp = pair.rp
PROJECT = "e557_two_stage_effect_regression"
METHODS = ("last","both","mean")


class Predictor:
    def __init__(self,histories):
        self.histories = histories

    fit_data = staticmethod(fit)

    def forecast(self,model,x):
        center,scale,intercept,slope = model
        mean = intercept.reshape(3,2,4)
        return mean+(((x-center)/scale)@slope).reshape(3,2,4),mean

    @lru_cache(maxsize=512)
    def model(self,w,ctx,slot,directions,date,blocked):
        h = self.histories[w]
        menu = h.menu(*ctx)
        rows = np.flatnonzero((h.data.day+1<date)&~np.isin(h.data.day,blocked))
        days = h.data.day[rows]
        assert len(rows) and (days+1<date).all()
        ids = np.array(directions)
        features = np.column_stack((h.data.features[slot,menu[ids[0],rows],rows],h.extras(ctx[1]%2)[rows]))
        costs = h.data.delta[menu[ids][:,rows],rows].swapaxes(0,1)
        model = self.fit_data(features,costs-costs[:,:1],days)
        return model,days.max()

    def predict(self,ctx,slot,directions,prior,x,date,blocked,flows=None):
        outputs = []
        for w,h in enumerate(self.histories):
            model,latest = self.model(w,ctx,slot,tuple(directions),date,tuple(blocked))
            effects,mean = self.forecast(model,x)
            menu = h.menu(*ctx)
            features = np.column_stack((h.data.features[slot,menu[directions[0]],h.rows],h.extras(ctx[1]%2)))
            near = rp.neighbors(h,features,date,blocked,x)
            local = h.data.delta[menu[directions][:,near],near].mean(1)
            reference = local[prior]
            outputs.append((reference+effects-effects[prior],reference+mean-mean[prior],local,
                            h.data.neutral[near,:,0].mean(0),latest))
        ridge,mean,near,volume,dates = zip(*outputs)
        return np.stack(ridge),np.stack(mean),np.stack(near),np.stack(volume),max(dates)


class Controller:
    def __init__(self,predictor,method):
        self.predictor = predictor
        self.method = method
        self.forecasts = []

    def __call__(self,histories,ctx,slot,ids,preferred,x,date,blocked,flows=None):
        if slot==0:
            return rp.choose(histories,ctx,slot,ids,preferred,x,date,blocked)
        if slot==1:
            base,n,last = rp.choose(histories,ctx,slot,ids,preferred,x,date,blocked)
            directions = ids[::3]
            prior = base//3%3
        else:
            directions = ids
            prior = 0
            base,n,last = rp.choose(histories,ctx,slot,ids,preferred,x,date,blocked)
        if not n:
            return int(directions[prior]),0,None
        ridge,mean,local,volume,latest = self.predictor.predict(ctx,slot,directions,prior,x,date,blocked,flows)
        assert latest+1<date
        pred = ridge
        if slot==1 and self.method=="last":
            pred = local
        elif self.method=="mean":
            pred = mean
        direction = pair.choose_direction(pred,volume,prior,"guard")
        self.forecasts.append((date,slot,directions.copy(),[(a[:,2]-a[:,1]).mean(0) for a in (ridge,mean,local)]))
        return int(directions[direction]),n,max(last,latest)


def errors(pred):
    out = []
    for (seed,stage,world,slot),g in pred.groupby(["seed","stage","world","slot"]):
        g = g[abs(g.flow)>1e-8]
        y = pair.paired.signed(g.air)
        group = dict(seed=seed,stage=stage,world=world,slot=slot,changed=len(g))
        for k in ("ridge","mean","near"):
            p = pair.paired.signed(g[k+"_air"])
            # A model abstention on a non-tied outcome earns no correct decision.
            nz = y!=0
            out.append(dict(**group,model=k,nonties=int(nz.sum()),abstained=int(((p==0)&nz).sum()),
                   correct=int(((p==y)&nz).sum()),simple=int(((pair.paired.signed(g.flow)==y)&nz).sum()),
                   air_abs_error=abs(g.air-g[k+"_air"]).sum(),nh_abs_error=abs(g.nh-g[k+"_nh"]).sum()))
    return pd.DataFrame(out)


def run(root,seed,pilot,project=PROJECT,predictor_type=Predictor,controller_type=Controller,methods=METHODS):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    histories = [rp.history(root,seed,w,False) for w in rp.WORLDS]
    pred = predictor_type(histories)
    prev = pd.read_csv(pair.HERE/"decisions.csv").query("method=='guard' and seed==@seed")
    pairs = pd.read_csv(root/pair.paired.PROJECT/f"s{seed}"/"pairs.csv").query("last==0")
    metrics,logs,forecasts,matched = [],[],[],[]
    for stage in ("fit","check"):
        for method in methods:
            cells = []
            for world in rp.WORLDS:
                control = controller_type(pred,method)
                cell = rp.evaluate(root,seed,stage,world,study,histories,control)
                data,menu,plans,log = cell
                if hasattr(control,"verify_previews") and seed==10 and world=="raw":
                    control.verify_previews(len(log))
                cells.append(cell)
                rec = pd.DataFrame(log).set_index(["day","member"])
                ref = prev.query("stage==@stage and world==@world").set_index(["day","member"]).loc[rec.index]
                np.testing.assert_array_equal(rec.plan,ref.plan)
                assert (rec.history>0).all()
                if method=="last":
                    np.testing.assert_array_equal(rec.at60,ref.at60)
                    actual = pairs.query("stage==@stage and world==@world").set_index(["day","member"])
                    iterator = iter(control.forecasts)
                    for r in range(len(data.day)):
                        key = str(data.day[r]),data.member[r]
                        if key not in rec.index:
                            continue
                        for slot in (1,2):
                            day,idx,directions,values = next(iterator)
                            assert idx==slot and day==data.day[r]
                            route = menu[directions,r]
                            truth = data.delta[route[2],r]-data.delta[route[1],r]
                            flow = data.flow[slot,route[2],r]-data.flow[slot,route[1],r]
                            if slot==1:
                                a = actual.loc[key]
                                np.testing.assert_allclose([flow*.25,*truth[1]],a[["air15","air120","nh120","do120","mean_nh120"]].to_numpy(float),rtol=0,atol=1e-8)
                            report = dict(seed=seed,stage=stage,world=world,day=key[0],member=key[1],
                                          slot=slot,flow=flow,air=truth[1,0],nh=truth[1,1])
                            for k,v in zip(("ridge","mean","near"),values):
                                report[k+"_air"],report[k+"_nh"] = v[1,:2]
                            forecasts.append(report)
                logs.extend(dict(method=method,**v) for v in log)
            random,perms = rp.matched(cells)
            matched.extend(dict(seed=seed,stage=stage,method=method,**p) for p in perms)
            for world,(data,menu,plans,_),expected in zip(rp.WORLDS,cells,random):
                rows = np.arange(len(data.day))
                for name,c in ((method,data.delta[menu[plans["replan"],rows],rows]),(method+"_matched",expected)):
                    metrics.extend(rp.metrics(data,c,dict(seed=seed,stage=stage,world=world,method=name)))
            print(seed,stage,method,"verified",flush=True)
            if pilot:
                return pred
    dest = root/project/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,items in (("metrics",metrics),("decisions",logs),("forecasts",forecasts),("matched",matched)):
        pd.DataFrame(items).to_csv(dest/f"{name}.csv",index=False)
    return pred


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions","forecasts","matched"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="forecasts":
                errors(d).to_csv(HERE/"accuracy.csv",index=False)
            if name=="metrics":
                d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                rp.policies.guard.six_conditions(d.rename(columns={"saving":"saving_pct"})).to_csv(HERE/"six_conditions.csv",index=False)
