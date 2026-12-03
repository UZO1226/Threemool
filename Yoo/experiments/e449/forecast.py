"""Use one guarded flow projection and matched historical residual costs."""
import argparse
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e439"))
import direct
sys.path.insert(0,str(HERE.parent/"e440"))
import stable
spec = importlib.util.spec_from_file_location("paired_water_observer", HERE.parent/"e283"/"feedback.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)

planner = direct.planner
PROJECT = "e449_projected_flow_costs"
METHODS = ("pre", "projected")
FIRST = direct.IDS % 2


def immediate(flow, water):
    """Contribution of exactly one executed transition to each endpoint."""
    values = np.stack((.25*flow, 15.*(water[...,0]>4), 15.*(water[...,1]>2), water[...,0]), axis=-1)
    output = np.repeat(values[...,None,:], 2, axis=-2)
    output[...,3] /= np.array([95,120])
    return output


@dataclass
class Bank:
    day: np.ndarray
    features: np.ndarray
    remainder: np.ndarray
    air_base: np.ndarray


def build(case):
    sample = direct.extract(case)
    rows = np.flatnonzero(sample.active)
    step = 14+6*((case.code[rows]-1)//3)
    flow = case.actions[0,rows,:2]
    water = np.stack([case.paths[bit,rows,step,1:] for bit in range(2)],axis=1)
    features = []
    for bit in range(2):
        features.append(np.column_stack((sample.x[rows],step,flow[:,bit],water[:,bit]-sample.x[rows,3:5])))
    delta = sample.outcomes[rows]-sample.neutral[rows,None]
    costs = immediate(flow,water)[:,FIRST]
    for i, mask in enumerate(direct.IDS):
        np.testing.assert_array_equal(case.paths[mask,rows,step,0],flow[:,FIRST[i]])
        np.testing.assert_array_equal(case.paths[mask,rows,step,1:],water[:,FIRST[i]])
    remainder = delta-costs
    np.testing.assert_allclose(remainder+costs,delta,atol=1e-9,rtol=0)
    return Bank(sample.days[rows],np.stack(features,axis=1),remainder,sample.neutral[rows,:,0])


def neighbors_for(bank, keep, query, bit, width):
    hist = bank.features[keep,bit,:width]
    scale = hist.std(axis=0)
    scale[scale<1e-8]=1
    distance = np.square((hist-query[bit,:width])/scale).sum(axis=1)
    nearest = keep[np.argsort(distance,kind="stable")]
    _, first = np.unique(bank.day[nearest],return_index=True)
    neighbors = nearest[np.sort(first)[:5]]
    assert len(np.unique(bank.day[neighbors]))==len(neighbors)
    return neighbors


def estimate(bank, keep, query, cost, width):
    delta = np.empty((len(direct.IDS),2,4))
    reference = np.empty((len(direct.IDS),2))
    for bit in range(2):
        neighbors = neighbors_for(bank,keep,query,bit,width)
        chosen = FIRST==bit
        delta[chosen] = bank.remainder[neighbors].mean(0)[chosen]+cost[bit]
        reference[chosen] = bank.air_base[neighbors].mean(0)
    return delta,reference


def select(banks, eligible, query, cost, method):
    if not all(len(k) for k in eligible):
        return 0, None
    normalized, differences = [], []
    for bank,keep in zip(banks,eligible):
        d, volume = estimate(bank,keep,query,cost,8 if method=="pre" else 10)
        differences.append(d)
        value = d.copy()
        value[...,0] *= 100/volume
        normalized.append((value-stable.LIMIT)/stable.UNIT)
    _, (i,) = direct.best_index(np.concatenate(normalized,axis=1))
    return int(direct.IDS[i]), differences


def live(study, case, stage, world, dyn, banks, method, selector=select, release_projection=None, forecast_input=None, pass_decision_date=False):
    start = np.where(case.code,12+6*((case.code-1)//3),120)
    dates = case.day.astype("datetime64[D]")
    dates_used = np.unique(dates)
    exclude = np.unique(np.r_[dates_used-1,dates_used,dates_used+1])
    candidates = {d:[np.flatnonzero((b.day+1<d)&~np.isin(b.day,exclude)) for b in banks] for d in dates_used}
    picks = np.zeros(len(dates),int)
    count = np.zeros(len(dates),int)
    errors, observed = [], []
    predictions = {}
    env = study.envs[world]
    def decide(t, obs, log, base, goal, candidate, accepted):
        allow = (t==start)&(candidate<base)
        rows = np.flatnonzero(t==start+2)
        if len(rows):
            proposed = np.where(accepted,candidate,base)
            flow = np.stack((np.minimum(base,proposed)[rows],np.maximum(base,proposed)[rows]),axis=1)
            x = planner.features(np.stack([item[rows] for item in log[-3:]],axis=1),flow[:,0],flow[:,1])
            assert env.t==t
            np.testing.assert_array_equal(obs[rows],case.sensors[0,rows])
            np.testing.assert_array_equal(flow,case.actions[0,rows,:2])
            forecast_obs, forecast_exo = obs[rows], env.x["exo"][rows,t]
            if forecast_input is not None:
                forecast_obs, forecast_exo = forecast_input(dates[rows],t,forecast_obs,forecast_exo)
            water = []
            for bit in range(2):
                zones = env.x["frac"][rows,t]*flow[:,bit,None]
                forecast = quality.forecast(dyn,forecast_obs[:,:5],forecast_exo,zones,env.prev_zone[rows])
                water.append(np.column_stack((forecast[:,0],forecast[:,2:].max(axis=1))))
            predicted = np.stack(water,axis=1)
            if np.any(flow[:,0]==flow[:,1]):
                same = flow[:,0]==flow[:,1]
                np.testing.assert_array_equal(predicted[same,0],predicted[same,1])
            terms = immediate(flow,predicted)
            release = None
            if release_projection is not None:
                release = release_projection(study, dyn, forecast_obs, forecast_exo, env.x["frac"][rows,t],
                                             env.prev_zone[rows], flow, predicted)
            for j,r in enumerate(rows):
                query = np.column_stack((np.broadcast_to(x[j],(2,6)),[t,t],flow[j],predicted[j]-x[j,3:5]))
                args = () if release is None else (release[j],)
                context = {"decision_date":dates[r]} if pass_decision_date else {}
                picks[r], costs = selector(banks,candidates[dates[r]],query,terms[j],method,*args,**context)
                count[r] += 1
                if costs is not None:
                    predictions[r] = costs
                observed.append((r,t,predicted[j].copy(),flow[j].copy()))
        rows = np.flatnonzero((start+2<=t)&(t<start+6))
        if len(rows):
            high = (picks[rows] & (1<<(t-start[rows]-2)))!=0
            allow[rows] = np.where(high,candidate[rows]>base[rows],candidate[rows]<base[rows])
        return allow
    trace,_ = planner.prior.pi.simulate(study,world,study.dates[stage],case.code,"both",
                                        initial_pulse=False,recovery_switch=decide)
    np.testing.assert_array_equal(count,(case.code>0).astype(int))
    np.testing.assert_array_equal(trace,case.paths[picks,np.arange(len(dates))])
    # Score archived counterfactuals only after the live rollout has finished.
    truth = direct.extract(case)
    w = direct.WORLDS.index(world)
    for r,t,projected,flow in observed:
        realized = np.stack([case.paths[bit,r,t,1:] for bit in range(2)])
        for bit in range(2):
            errors.append(dict(day=case.day[r],member=case.member[r],bit=bit,step=t,
                               projected_nh=projected[bit,0],projected_do=projected[bit,1],
                               realized_nh=realized[bit,0],realized_do=realized[bit,1],flow=flow[bit]))
    fits = []
    for r, forecasts in predictions.items():
        actual = truth.outcomes[r]-truth.neutral[r,None]
        abs_error = np.abs(forecasts[w]-actual).mean(axis=0)
        paired_air_error = np.abs((forecasts[w][:,:,0]-forecasts[w][:1,:,0])-(actual[:,:,0]-actual[:1,:,0]))[1:].mean(axis=0)
        for j,end in enumerate((95,120)):
            fits.append(dict(day=case.day[r],member=case.member[r],end=end,air_contrast_mae=paired_air_error[j],
                             **dict(zip(direct.MEASURES,abs_error[j]))))
    return picks, trace, errors, fits


def run(root,seed,smoke):
    banks = [build(planner.expanded.load(root,seed,w)) for w in direct.WORLDS]
    study = planner.prior.pi.HistoricalStudy(seed,root/PROJECT)
    dyn = quality.observer(root)
    metrics, water, costs = [], [], []
    for stage in stable.STAGES:
        for world in stable.WORLDS:
            case = planner.prior.load(root,seed,stage,world)
            cell = stable.load(root,seed,stage,world)
            first_trace = None
            for method in METHODS:
                ids, trace, prediction, cost = live(study,case,stage,world,dyn,banks,method)
                context = dict(seed=seed,stage=stage,world=world,method=method)
                costs.extend(dict(**context,**v) for v in cost)
                if first_trace is None:
                    first_trace = trace
                    water.extend(dict(seed=seed,stage=stage,world=world,**v) for v in prediction)
                    original_pred = prediction
                else:
                    assert prediction == original_pred
                delta = cell.delta[np.arange(len(ids)),np.searchsorted(stable.MASKS,ids)].mean(0)
                for j,endpoint in enumerate(stable.CONDITIONS):
                    d = delta[j]
                    pct = -100*d[0]/cell.air_base[j]
                    safe = (d[1:]<=stable.LIMIT[1:]+1e-9).all()
                    metrics.append(dict(**context,endpoint=endpoint,saving_pct=pct,safe=safe,half=safe and pct>=.5-1e-9,
                                        changed_paths=(first_trace!=trace).any(axis=(1,2)).sum(),**dict(zip(direct.MEASURES,d))))
                if not smoke:
                    planner.prior.pi.publish(study.out/f"{stage}_{world}_{method}.npz",day=case.day,member=case.member,
                                             mask=ids,trace=trace)
            if smoke:
                assert costs and water
                print(seed,stage,world,"verified one-step costs and both 120-step controls",flush=True)
                return
        print(seed,stage,"complete",flush=True)
    for name,rows in (("metrics",metrics),("water",water),("cost_error",costs)):
        pd.DataFrame(rows).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        for name in ("metrics","water","cost_error"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            if name=="metrics":
                d.to_csv(HERE/"metrics.csv",index=False)
                d.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            if name=="cost_error":
                d.groupby(["seed","stage","world","method","end"])[list(direct.MEASURES)].mean().to_csv(HERE/"cost_mae.csv")
            if name=="water":
                for field in ("nh","do"):
                    d[field]=(d[f"projected_{field}"]-d[f"realized_{field}"]).abs()
                d.groupby(["seed","stage","world","bit"])[["nh","do"]].mean().to_csv(HERE/"water_mae.csv")
