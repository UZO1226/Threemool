"""Fit a shared correction from the observed response after a 45 minute supply choice."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e683"))
from retrain import (Controller, KEY, augment, learn, metrics, native, neutral_days,
                     prior, read, score, verify_endpoints)
from recursive import fit_contrast


class ResponseController(Controller):
    @staticmethod
    def observation(x):
        x = np.atleast_2d(x)
        return np.column_stack((x[:,:5],x[:,5]+x[:,10],x[:,11]-x[:,1],x[:,12]-x[:,2]))

    def choose(self,node,observed):
        if node>=4:
            state = self.observation(observed)
            padded = np.zeros((len(state),15))
            padded[:,:8] = state
            observed = padded
        return super().choose(node,observed)


def install(model,node,x,difference,weight):
    center,scale,offset,beta = fit_contrast(x,difference,weight)
    width,k = beta.shape
    model.center[node],model.scale[node],model.offset[node],model.beta[node] = 0.,1.,0.,0.
    model.center[node,:width],model.scale[node,:width] = center,scale
    model.offset[node,:k],model.beta[node,:width,:k] = offset,beta


def update(bank,observed,current,price):
    active = np.flatnonzero(bank.frame.active)
    days = bank.frame.day.iloc[active]
    weight = 1/days.map(days.value_counts()).to_numpy()
    cost = np.zeros(bank.delta.shape[:2])
    for (_,r),w in zip(sorted(bank.frame.groupby(["seed","world"]).indices.items()),price):
        norm = bank.delta[r]/prior.nearby.policy.SCALE
        norm[...,0] *= 100/bank.base[r,:,0].mean(axis=0)
        cost[r] = (norm*w).sum(axis=(-2,-1))/len(r)
    cost = cost[active]/weight[:,None]
    x = observed[active]
    rr = np.arange(len(x))[:,None]
    branch = np.column_stack([2*p+current.choose(1+p,x[:,2*p,:10]) for p in range(3)])
    features = x[rr,branch]
    diff = cost[rr,2*branch+1]-cost[rr,2*branch]
    flat = features.reshape(-1,15)
    response = ResponseController.observation(flat)
    models = {}
    for name in ("reproduce","early","response"):
        if name=="reproduce":
            model = deepcopy(current)
        else:
            model = ResponseController(*(v.copy() for v in vars(current).values()))
            width = 5 if name=="early" else 8
            install(model,4,response[:,:width],diff.reshape(-1,1),np.repeat(weight/3,3))
            for field in vars(model).values():
                field[5:] = field[4]
        final = 2*branch
        for b in range(6):
            take = branch==b
            if take.any():
                final[take] += model.choose(4+b,features[take])
        values = cost[rr,final]
        install(model,0,x[:,0,:5],values[:,1:]-values[:,:1],weight)
        if name=="reproduce":
            for field in vars(current):
                np.testing.assert_allclose(getattr(model,field),getattr(current,field),rtol=0,atol=1e-10)
        else:
            models[name] = model
    return models


def run(root,pilot):
    bank,cuts,_ = prior.nearby.load(root)
    x,context = native(root,bank)
    extra,base = neutral_days(root)
    donors = read(root)
    src = HERE.parent/"e683"
    old = pd.read_csv(src/"decisions.csv").query("mode=='requested'").set_index(KEY)
    original = old.loc[pd.MultiIndex.from_frame(bank.frame[KEY])].reset_index()
    logs,programs = [],{}
    with np.load(root/"e683_retrained_controllers/controllers.npz") as archive:
        for c,donor in enumerate(donors):
            joined,allx = augment(bank,x,donor,extra,base)
            dates = pd.to_datetime(joined.frame.day)
            for cut,rows in bank.frame.groupby(cuts).indices.items():
                rows = rows[context[rows]==c]
                if pilot:
                    rows = rows[(cut=="2021-07-26") & (bank.frame.seed.to_numpy()[rows]==11)]
                if not len(rows):
                    continue
                cutoff = pd.Timestamp(cut)
                past = np.flatnonzero(joined.frame.stage.isin(("fit","aux")) & (dates+pd.Timedelta(days=1)<cutoff))
                history = SimpleNamespace(frame=joined.frame.iloc[past].reset_index(drop=True),
                                          base=joined.base[past],delta=joined.delta[past])
                current = Controller.restore(archive,f"{c}_{cut}")
                expected = current.follow(len(rows),lambda i,b,k:x[rows[i],b,:k])
                np.testing.assert_array_equal(expected,original.arm.to_numpy()[rows])
                step = original.step.to_numpy()[rows]
                assert (step==step[0]).all()
                if step[0]>=0:
                    _,training,saved = learn(history,allx[past],np.arange(len(past)),np.empty(0,int))
                    winner = [v["step"] for v in training if v["mode"]=="pool" and v.get("chosen",False)]
                    assert winner==[step[0]]
                    models = update(history,allx[past],current,saved["pool_prices"][step[0]])
                else:
                    assert history.frame.loc[history.frame.active,"day"].nunique()<2
                    models = {name:ResponseController.default() for name in ("early","response")}
                for name,model in models.items():
                    arm = model.follow(len(rows),lambda i,b,k:x[rows[i],b,:k])
                    logs.append(bank.frame.iloc[rows][KEY+["active"]].assign(mode=name,cutoff=cut,row=rows,
                                training_context=c,arm=arm,branch=arm//2))
                    programs.setdefault(name,{}).update(model.arrays(f"{c}_{cut}"))
    log = pd.concat(logs,ignore_index=True)
    assert not log.duplicated(["mode","row"]).any()
    if pilot:
        assert log.groupby("mode").size().eq(120).all()
        print(metrics(bank,log).query("control=='policy'")[["world","mode","end","saving","half"]].to_string(index=False))
        return
    assert len(log)==2*len(bank.frame)
    table,seeds = score(bank,log)
    six = verify_endpoints(root,log,table)
    out = root/"e685_observed_supply_response"
    out.mkdir(exist_ok=True)
    for name,arrays in programs.items():
        with TemporaryDirectory(dir=out) as folder:
            temp = Path(folder)/f"{name}.npz"
            np.savez_compressed(temp,**arrays)
            with np.load(temp) as f:
                for (c,cut),g in log[log["mode"].eq(name)].groupby(["training_context","cutoff"]):
                    r = g.row.to_numpy()
                    model = ResponseController.restore(f,f"{c}_{cut}")
                    np.testing.assert_array_equal(model.follow(len(r),lambda i,b,k:x[r[i],b,:k]),g.arm)
            temp.replace(out/temp.name)
    for name,data in (("decisions",log),("metrics",table),("by_seed",seeds),("six_conditions",six)):
        data.to_csv(HERE/f"{name}.csv",index=False)
    print(seeds.groupby(["mode","control"])[["fit","check","both"]].sum().to_string(),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    run(a.root,a.pilot)
