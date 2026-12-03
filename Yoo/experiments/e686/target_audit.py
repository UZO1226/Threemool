"""Test feasibility with cold starts preserved and exact costs under the already fitted prices."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e684"))
from continuation_limits import Controller,KEY,menus,native,prior,solve,lottery
from retrain import augment,learn,neutral_days,read,score,verify_endpoints


def fixed_prices(root,bank,x,log,seeds):
    extra,base = neutral_days(root)
    coefficients = np.zeros((len(log),2,4))
    records = []
    for c,donor in enumerate(read(root)):
        joined,observed = augment(bank,x,donor,extra,base)
        dates = pd.to_datetime(joined.frame.day)
        for cut,r in log.groupby("cutoff").indices.items():
            r = r[(log.training_context.to_numpy()[r]==c)&np.isin(log.seed.to_numpy()[r],seeds)]
            if not len(r):
                continue
            step = log.step.to_numpy()[r]
            assert (step==step[0]).all()
            eligible = joined.frame.stage.isin(("fit","aux")) & (dates+pd.Timedelta(days=1)<pd.Timestamp(cut))
            hist = SimpleNamespace(frame=joined.frame[eligible].reset_index(drop=True),
                                   base=joined.base[eligible],delta=joined.delta[eligible])
            if step[0]<0:
                assert hist.frame.loc[hist.frame.active,"day"].nunique()<2
                continue
            _,steps,archive = learn(hist,observed[eligible],np.arange(len(hist.frame)),np.empty(0,int))
            chosen = [v["step"] for v in steps if v["mode"]=="pool" and v.get("chosen",False)]
            assert chosen==[step[0]]
            prices = archive["pool_prices"][step[0]]
            assert np.isclose(prices.sum(),1) and (prices>0).all()
            for ((seed,world),ix),price in zip(sorted(hist.frame.groupby(["seed","world"]).indices.items()),prices):
                take = r[(log.seed.to_numpy()[r]==seed)&(log.world.to_numpy()[r]==world)]
                if not len(take):
                    continue
                denom = hist.base[ix,:,0].mean(axis=0)
                weights = price/prior.nearby.policy.SCALE
                weights[:,0] *= 100/denom
                coefficients[take] = weights
                for j,end in enumerate(prior.nearby.ENDS):
                    records.append(dict(context=c,cutoff=cut,seed=seed,world=world,end=end,step=step[0],
                                        neutral_air=denom[j],days=hist.frame.day.iloc[ix].nunique()) |
                                   dict(zip(prior.nearby.FIELDS,price[j])))
    selected = log.seed.isin(seeds) & log.step.ge(0)
    assert (coefficients[selected]>0).all()
    return (bank.delta*coefficients[:,None]).sum(axis=(-1,-2)),records


def run(root,pilot):
    seeds = [11] if pilot else range(10,15)
    bank,_,_ = prior.nearby.load(root)
    x,context = native(root,bank)
    idx = pd.MultiIndex.from_frame(bank.frame[KEY])
    log = pd.read_csv(HERE.parent/"e683/decisions.csv").query("mode=='requested'").set_index(KEY).loc[idx].reset_index()
    with np.load(root/"e683_retrained_controllers/controllers.npz") as f:
        models = {k[:-7]:Controller.restore(f,k[:-7]) for k in f if k.endswith("_center")}
    original = menus(x,models,context,log)
    scores,prices = fixed_prices(root,bank,x,log,seeds)
    old = pd.read_csv(HERE.parent/"e684/bounds.csv").query("method=='requested'").set_index(["seed","stage","menu","scope"])
    coll,plans,witness,ambiguity = [],[],[],[]
    groups = log.groupby(prior.nearby.policy.KEY).indices
    cold = log.step.lt(0).to_numpy()
    assert not log.loc[cold,"arm"].any() and not log.loc[cold,"stage"].eq("check").any()
    for name in ("first_last","all"):
        allowed = original[name].copy()
        allowed[cold] = log.arm.to_numpy()[cold,None]
        rr = np.arange(len(log))
        values = scores[rr[:,None],allowed]
        chosen = values.argmin(axis=1)
        ties = values<=values.min(axis=1,keepdims=True)+1e-12*np.maximum(1,np.abs(values).max(axis=1,keepdims=True))
        minimum = allowed[rr,chosen]
        tied = np.where(ties,allowed,minimum[:,None])
        plans.append(log.assign(row=rr,arm=minimum,mode=name))
        for seed in seeds:
            for stage in ("fit","check"):
                for kind,options in (("physical",allowed),("minimum_ties",tied)):
                    blocks = {}
                    for w in ("raw","refit"):
                        r = groups[seed,stage,w]
                        arrays = bank.delta[r[:,None],options[r]].copy()/len(r)
                        arrays[...,0] *= 100/bank.base[r,:,0].mean(axis=0)
                        blocks[w] = arrays.reshape(len(r),options.shape[1],8)
                        if kind=="minimum_ties":
                            # A nominal tie can leave an identical physical outcome vector.
                            unique = np.any(np.ptp(arrays,axis=1)>1e-9,axis=(1,2))
                            ambiguity.append(dict(seed=seed,stage=stage,world=w,menu=name,
                                cold_active=int((cold[r]&log.active.to_numpy()[r]).sum()),different_costs=int(unique.sum())))
                    scopes = ("raw","refit","paired") if kind=="physical" else ("raw","refit")
                    for scope in scopes:
                        worlds = ("raw","refit") if scope=="paired" else (scope,)
                        matrix = np.concatenate([blocks[w] for w in worlds],axis=-1)
                        pick = solve(matrix)
                        _,_,hi,lo = lottery(matrix)
                        rec = dict(seed=seed,stage=stage,menu=name,kind=kind,scope=scope)
                        integer,fractional = pick is not None,hi<=1e-8
                        assert not integer or fractional
                        if kind=="physical":
                            ref = old.loc[seed,stage,name,scope]
                            assert integer<=ref.integer and fractional<=ref.fractional
                            if stage=="check":
                                assert (integer,fractional)==(ref.integer,ref.fractional)
                        coll.append(rec|dict(integer=integer,fractional=fractional,upper=hi,lower=lo))
                        if integer:
                            for w in worlds:
                                r = groups[seed,stage,w]
                                arm = options[r,pick]
                                np.testing.assert_array_equal(arm[cold[r]],log.arm.to_numpy()[r][cold[r]])
                                outcome = bank.delta[r,arm].mean(axis=0)
                                outcome[:,0] *= 100/bank.base[r,:,0].mean(axis=0)
                                assert (outcome<=prior.nearby.policy.LIMIT+1e-8).all()
                                witness.append(log.iloc[r][["day","member","world"]].assign(**rec,arm=arm,option=pick))
    result = pd.concat(plans,ignore_index=True).query("seed in @seeds")
    metrics,passed = score(bank,result)
    table = pd.DataFrame(coll)
    byseed = []
    for form in ("integer","fractional"):
        cells = table.pivot(index=["seed","stage","menu","kind"],columns="scope",values=form)
        cells["independent"] = cells.raw & cells.refit
        records = cells[["paired","independent"]].stack().astype(bool).unstack("stage")
        records["both"] = records.fit & records.check
        byseed.append(records.reset_index().assign(form=form))
    summary = pd.concat(byseed)
    print(summary.query("form=='integer'").groupby(["menu","kind","scope"])[["fit","check","both"]].sum().to_string())
    print(passed.query("control=='policy'").groupby("mode")[["fit","check","both"]].sum().to_string())
    if not pilot:
        six = verify_endpoints(root,result,metrics)
        for label,data in (("bounds",table),("bound_seeds",summary),("scalar_seeds",passed),("metrics",metrics),
                           ("choices",result[KEY+["cutoff","mode","step","training_context","active","arm"]]),
                           ("six_conditions",six),("prices",pd.DataFrame(prices)),("ties",pd.DataFrame(ambiguity)),
                           ("witness",pd.concat(witness,ignore_index=True))):
            data.to_csv(HERE/f"{label}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(a.root,a.pilot)
