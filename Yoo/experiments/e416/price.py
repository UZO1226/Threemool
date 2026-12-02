"""Fit one flow price to constrained day and next-day outcomes at four decisions."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import branches

gate, policy, pi = branches.gate, branches.policy, branches.pi
capacity = policy.capacity
PROJECT = "e416_price_policy"


def choose(actions, price):
    low, high, low_risk, high_risk, base = np.moveaxis(actions,-1,0)
    gap = (high-low)/pi.AIR_MAX
    gain = low_risk-high_risk
    ratio = np.divide(gain,gap,out=np.zeros_like(gain),where=gap>0)
    risk_only = (gain>0) | ((gain==0) & (base==high))
    return (gap>0) & np.where(price==0,risk_only,ratio>price)


def grid(cases, keep):
    values = [np.array([np.inf,0.,np.nextafter(0.,1.)])]
    for case in cases.values():
        selected = case.actions[:,keep & (case.code>0)]
        low, high, lr, hr, _ = np.moveaxis(selected,-1,0)
        valid = (high>low) & (lr>hr)
        values.append((lr[valid]-hr[valid])/((high[valid]-low[valid])/pi.AIR_MAX))
    return np.unique(np.concatenate(values))[::-1]


def route(actions, price):
    # price has one column per route or can be broadcast across routes.
    rows = np.arange(actions.shape[1])
    prefix = np.zeros(np.broadcast_shapes(price.shape,(len(rows),)),int)
    for slot in range(4):
        width = 1 << slot
        node = width-1+prefix
        prefix += width*choose(actions[node,rows],price)
    return prefix


@dataclass
class Case:
    day: np.ndarray
    code: np.ndarray
    member: np.ndarray
    actions: np.ndarray
    sensors: np.ndarray
    paths: np.ndarray
    neutral: np.ndarray


def verify_controls(root,seed,stage,world,c,old):
    rows = np.arange(len(c.day))
    for mode in ("cut","off","both","lower","higher","cut_filtered","raise_filtered"):
        prefix = np.zeros(len(rows),int)
        for t in range(4):
            width = 1 << t
            a = c.actions[width-1+prefix,rows]
            low, high, low_risk, high_risk, base = a.T
            base_high = base==high
            if mode=="cut":
                high_selected = np.zeros(len(rows),bool)
            elif mode=="off":
                high_selected = base_high
            elif mode=="both":
                high_selected = ~base_high
            elif mode=="higher":
                high_selected = (high_risk>low_risk) | ((high_risk==low_risk)&base_high)
            elif mode=="lower":
                high_selected = choose(a,0.)
            elif mode=="cut_filtered":
                high_selected = base_high & (low_risk>=high_risk)
            else:
                high_selected = base_high | (high_risk<low_risk)
            prefix += width*((high>low)&high_selected)
        paths = c.paths[prefix,rows]
        if mode in policy.model.mag.MENU:
            reference = old.paths[policy.model.mag.MENU.index(mode)]
        else:
            project = gate.PROJECT if mode in ("lower","higher") else "e415_directional_feedback"
            name = mode.split("_")[0]
            with np.load(root/project/f"s{seed}"/f"{stage}_{world}_{name}.npz") as f:
                for key in ("day","member","code"):
                    np.testing.assert_array_equal(f[key],getattr(c,key))
                reference = f["trace"]
        np.testing.assert_array_equal(paths,reference)


def load(root,seed,stage,world):
    old = policy.load(root,seed,stage,world,"off")
    with np.load(root/branches.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
        for key in ("day","code","member"):
            np.testing.assert_array_equal(f[key],getattr(old,key))
        c = Case(**{k:f[k] for k in Case.__annotations__ if k!="neutral"},neutral=old.neutral)
    verify_controls(root,seed,stage,world,c,old)
    return c


def select_price(pieces, candidates):
    # Each plant/period keeps independent endpoints, denominators and water constraints.
    prepared = []
    for c,keep in pieces:
        costs = capacity.contributions(c.paths[:,keep],c.neutral[keep])
        prepared.append((c.actions[:,keep],costs,np.arange(keep.sum())))
    best, price = -np.inf, np.inf
    for i in range(0,len(candidates),128):
        batch = candidates[i:i+128]
        values = []
        for actions,costs,rows in prepared:
            picks = route(actions,batch[:,None])
            values.append(costs[rows,picks].sum(axis=1))
        total = np.concatenate(values,axis=1)
        safe = (total[...,1:]<=capacity.LIMIT[1:]+1e-10).all(axis=(1,2))
        scores = np.where(safe,-total[...,0].max(1),-np.inf)
        for j,score in enumerate(scores):
            if score>best+1e-10:
                best, price = float(score), float(batch[j])
    if np.isfinite(best):
        minima = []
        for c,keep in pieces:
            indices = np.flatnonzero(keep)
            masks = route(c.actions[:,keep],np.full(len(indices),price))
            trace = c.paths[masks,indices]
            for end in capacity.ENDS:
                ref = capacity.report.physical(c.neutral[indices],end).mean(0)
                diff = capacity.report.physical(trace,end).mean(0)-ref
                assert (diff[1:] <= capacity.LIMIT[1:]+1e-8).all()
                minima.append(-100*diff[0]/ref[0])
        np.testing.assert_allclose(min(minima),best,rtol=0,atol=1e-8)
    return price,best


def replay(study,stage,world,c,prices):
    start = np.where(c.code,6*((c.code-1)//3)+12,120)
    prefix = np.zeros(len(start),int)
    visits = np.zeros((len(start),4),int)
    def switch(t,obs,log,base,goal,candidate,accepted):
        use = (start==t) & (candidate<base)
        rows = np.flatnonzero((start+2<=t)&(t<start+6))
        if len(rows):
            slot = t-start[rows]-2
            width = 1 << slot
            node = width-1+prefix[rows]
            actual = np.where(accepted,candidate,base)
            low,high = np.minimum(base,actual),np.maximum(base,actual)
            state = study.agent.encoder.zs(study.agent._t(study.agent.obs_normalizer(obs)))
            lr = gate.risk(study.agent,state,low,False)
            hr = gate.risk(study.agent,state,high,False)
            a = np.column_stack((low,high,lr,hr,base))[rows]
            np.testing.assert_array_equal(a,c.actions[node,rows])
            np.testing.assert_array_equal(obs[rows],c.sensors[node,rows])
            pick_high = choose(a,prices[rows])
            prefix[rows] += width*pick_high
            use[rows] = np.where(pick_high,candidate[rows]>base[rows],candidate[rows]<base[rows])
            visits[rows,slot] += 1
        return use
    trace,_ = pi.simulate(study,world,study.dates[stage],c.code,"both",initial_pulse=False,recovery_switch=switch)
    np.testing.assert_array_equal(visits,np.repeat((c.code>0)[:,None],4,axis=1))
    np.testing.assert_array_equal(prefix,route(c.actions,prices))
    np.testing.assert_array_equal(trace,c.paths[prefix,np.arange(len(prefix))])
    return trace,prefix


def run(root,seed):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    fit = {w:load(root,seed,"fit",w) for w in pi.WORLDS}
    initial = gate.hashes(study.checkpoint)
    rules,metrics = [],[]
    fit_day = fit["raw"].day
    for stage in ("fit","check"):
        data = fit if stage=="fit" else {w:load(root,seed,stage,w) for w in pi.WORLDS}
        for c in data.values():
            np.testing.assert_array_equal(c.day,data["raw"].day)
        weeks = pd.DatetimeIndex(data["raw"].day).to_period("W").astype(str).to_numpy()
        prices = np.full(len(weeks),np.nan)
        for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
            use = weeks==fold if stage=="fit" else np.ones(len(weeks),bool)
            keep = policy.eligible(fit_day,data["raw"].day[use],stage=="fit")
            options = grid(fit,keep)
            pieces = [(c,keep) for c in fit.values()]
            price, value = select_price(pieces,options)
            prices[use] = price
            tag = dict(seed=seed,stage=stage,fold=fold,train_days=len(set(fit_day[keep])),candidates=len(options))
            def record(scope,chosen,score):
                rules.append(dict(**tag,scope=scope,price=chosen,feasible=np.isfinite(score),
                                  minimum=score if np.isfinite(score) else None))
            record("training",price,value)
            if stage=="check":
                combined = pieces+[(c,use) for c in data.values()]
                best, score = select_price(combined,options)
                assert score<=value+1e-8
                record("shared_oracle",best,score)
        assert not np.isnan(prices).any()
        for w,c in data.items():
            trace,prefix = replay(study,stage,w,c,prices)
            pi.publish(study.out/f"{stage}_{w}.npz",day=c.day,member=c.member,code=c.code,
                       price=prices,mask=prefix,trace=trace)
            for end in capacity.ENDS:
                ref = capacity.report.physical(c.neutral,end).mean(0)
                delta = capacity.report.physical(trace,end).mean(0)-ref
                saving = -100*delta[0]/ref[0]
                safe = (delta[1:]<=capacity.LIMIT[1:]+1e-9).all()
                metrics.append(dict(seed=seed,stage=stage,world=w,end=end,saving_pct=saving,safe=safe,
                                    half=safe and saving>=.5,**dict(zip(capacity.report.MEASURES,delta))))
    assert initial==gate.hashes(study.checkpoint)
    pd.DataFrame(rules).to_csv(study.out/"rules.csv",index=False)
    pd.DataFrame(metrics).to_csv(study.out/"metrics.csv",index=False)
    print(seed,"verified fitted controller",flush=True)


def self_check():
    a = np.zeros((15,2,5))
    a[:] = [4500.,4950.,1.,.5,4950.]
    a[2,:,2] = 0.
    np.testing.assert_array_equal(route(a,np.array([10.,np.inf])),[0,0])
    np.testing.assert_array_equal(route(a,np.array([9.,9.])),[13,13])
    a[:,:,2:4] = 1.
    np.testing.assert_array_equal(route(a,np.array([0.,np.nextafter(0.,1.)])),[15,0])
    a[:,:,1] = a[:,:,0]
    np.testing.assert_array_equal(route(a,np.zeros(2)),[0,0])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    self_check()
    if args.seed is not None:
        run(args.root,args.seed)
    elif not args.test:
        for name in ("rules","metrics"):
            df=pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)])
            df.to_csv(branches.HERE/(name+".csv"),index=False)
            if name=="metrics":
                df.groupby(["seed","stage"]).half.all().to_csv(branches.HERE/"by_seed.csv")
