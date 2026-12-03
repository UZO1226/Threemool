"""Use observed training constraint residuals to price paired action contrasts."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e671"))
from recursive import build, observations, train_policy, select, policy, metrics, capacity, CUTOFF

MODES = ("group","pool")
STEPS = 12


def learn(bank, x, past, evaluated):
    records, archive, policies = [],{},{}
    active = past[bank.frame.active.to_numpy()[past]]
    day = bank.frame.day.iloc[active]
    rr = np.arange(len(x))
    if day.nunique()<2:
        for mode in (*MODES,"initial"):
            policies[mode] = np.zeros(len(x),int)
        return policies,records,archive
    weights = 1/day.map(day.value_counts()).to_numpy()
    groups = [past[g] for _,g in sorted(bank.frame.iloc[past].groupby(["seed","world"]).indices.items())]
    norm = np.zeros_like(bank.delta)
    for r in groups:
        norm[r] = bank.delta[r]/policy.SCALE
        norm[r,:,:,0] *= 100/bank.base[r,:,0].mean(axis=0)
    visible = np.union1d(past,evaluated)
    for mode in MODES:
        theta = np.zeros((len(groups),2,4))
        choices = []
        ranked = []
        prices = []
        for step in range(STEPS):
            price = np.exp(theta-theta.max())
            price /= price.sum()
            prices.append(price)
            costs = np.zeros(norm.shape[:2])
            for group,r in enumerate(groups):
                costs[r] = (norm[r]*price[group]).sum(axis=(-1,-2))/len(r)
            costs[active] /= weights[:,None]
            tail = train_policy(x,costs,active,weights,"joint")
            parent = select(x[:,0,:5],costs[rr[:,None],tail],active,weights)
            arm = tail[rr,parent]
            gap = np.stack([norm[r,arm[r]].mean(axis=0)-policy.LIMIT/policy.SCALE for r in groups])
            worst = max(0.,gap.max())
            ranking = (round(worst,10),round(gap[...,0].max(),10),step)
            records.append(dict(mode=mode,step=step,violation=worst,worst_air=gap[...,0].max()))
            ranked.append(ranking)
            choices.append(arm)
            theta += .5*(gap if mode=="group" else gap.mean(axis=0))
        winner = min(ranked)[2]
        policies[mode] = choices[winner]
        if mode=="group":
            policies["initial"] = choices[0]
        else:
            np.testing.assert_array_equal(choices[0],policies["initial"])
        archive[mode+"_arms"] = np.array(choices,dtype=np.uint8)[:,visible]
        archive[mode+"_prices"] = np.array(prices)
        records[-STEPS+winner]["chosen"] = True
    archive["rows"] = visible
    return policies,records,archive


def run(root,pilot):
    b = build(root)
    x = observations(root,b)
    dates = pd.to_datetime(b.frame.day)
    cutoffs = dates.where(b.frame.stage.eq("fit"),dates[b.frame.stage.eq("check")].min()).dt.to_period("W-SUN").dt.start_time
    logs,training,archive = [],[],{}
    for cut,r in b.frame.groupby(cutoffs).indices.items():
        date = str(cut.date())
        if pilot and date!=CUTOFF:
            continue
        if pilot:
            r = r[b.frame.seed.to_numpy()[r]==11]
        past = np.flatnonzero(b.frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<cut))
        rules,steps,data = learn(b,x,past,r)
        archive.update({date+"_"+k:v for k,v in data.items()})
        training.extend(v|dict(chosen=v.get("chosen",False),cutoff=date) for v in steps)
        for mode,arms in rules.items():
            logs.append(b.frame.iloc[r][policy.KEY+policy.ID+["active"]].assign(
                cutoff=date,mode=mode,arm=arms[r],branch=arms[r]//2,row=r))
    log = pd.concat(logs)
    table = metrics(b,log)
    seeds = table.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
    if not pilot:
        seeds["both"] = seeds.fit & seeds.check
    upper,witnesses = [],[]
    for name,sub in log.groupby("mode"):
        bounds,wit = capacity(b,sub.assign(mode="joint"))
        upper.append(bounds.assign(mode=name))
        witnesses.append(wit.assign(mode=name))
    cert = pd.concat(upper)
    print(seeds.groupby(["mode","control"]).sum().to_string(),flush=True)
    print(cert.query("scope=='paired'").groupby(["mode","stage"]).possible.sum().to_string(),flush=True)
    if not pilot:
        np.savez_compressed(HERE/"iterations.npz",**archive)
        for fname,obj in (("decisions",log.drop(columns="row")),("metrics",table),("by_seed",seeds.reset_index()),
                          ("bounds",cert),("witness",pd.concat(witnesses)),("training",pd.DataFrame(training))):
            obj.to_csv(HERE/f"{fname}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(args.root,args.pilot)
