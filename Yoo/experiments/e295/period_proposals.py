"""Optimize the measured period outcome over only schedules actually offered on each date."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from proposed_schedules import LIMIT, PROJECT, SOURCES, STAGES, WORLDS, by_date, read_tables, save_complete


def optimize(cost, volume, allowed, *, allow_forced=False):
    # One binary variable per distinct offered schedule on each day, and a shared gain in percent.
    assert allowed.any(axis=1).all() and (volume > 0).all()
    if not allow_forced:
        assert allowed[:,0].all()
    idx, code = np.nonzero(allowed)
    n = allowed.shape[0]
    choices = len(code)
    sets = np.zeros((n, choices+1))
    sets[idx, np.arange(choices)] = 1
    lower_gain = -np.inf if allow_forced else 0.
    bounds = Bounds(np.r_[np.zeros(choices), lower_gain], np.r_[np.ones(choices), np.inf])
    limits = []
    upper = []
    for w in range(len(WORLDS)):
        effects = cost[w,idx,code]
        limits.append(np.r_[-100 * effects[:,0] / volume[w].sum(), 1.])
        upper.append(0.)
        for j, limit in enumerate(LIMIT):
            limits.append(np.r_[effects[:,j+1], 0.])
            upper.append(n*limit)
    objective = np.r_[np.zeros(choices), -1.]
    result = milp(objective, integrality=np.r_[np.ones(choices),0], bounds=bounds,
                  constraints=[LinearConstraint(sets,1.,1.), LinearConstraint(limits,-np.inf,upper)],
                  options={"mip_rel_gap":0.})
    if allow_forced and result.status == 2:
        return None
    if not result.success or result.status != 0:
        raise RuntimeError(result.message)
    x = result.x[:-1]
    np.testing.assert_allclose(x,np.rint(x),rtol=0,atol=1e-7)
    selected = x>.5
    np.testing.assert_array_equal(idx[selected], np.arange(n))
    ids = code[selected]
    effects = cost[:,np.arange(n),ids]
    water = effects[...,1:].mean(axis=1)
    assert (water <= LIMIT).all(), (water,LIMIT)
    percent = 100 * effects[...,0].sum(axis=1) / volume.sum(axis=1)
    bound = -result.mip_dual_bound
    np.testing.assert_allclose([percent.min(),bound], -result.fun, rtol=0, atol=1e-6)
    return ids, percent, water, bound


def probe():
    volume = np.full((2,3),100.)
    cost = np.zeros((2,3,4,4))
    cost[:,:,1,0] = [[3,4,-1],[1,5,2]]
    cost[:,:,1,1] = [[3,-3,0],[0,0,0]]
    cost[:,:,2,0] = [[2,3,5],[4,2,5]]
    cost[:,:,2,3] = [[.21,0,.24],[0,0,0]]
    cost[:,:,3,0] = 90
    allowed = np.array([[1,1,1,0],[1,1,1,0],[1,0,1,0]],bool)
    ids, pct, _, bound = optimize(cost,volume,allowed)
    values = []
    for candidate in product(*(np.flatnonzero(row) for row in allowed)):
        effect = cost[:,np.arange(3),candidate].mean(axis=1)
        if (effect[:,1:] <= LIMIT).all():
            values.append(effect[:,0].min())
    np.testing.assert_allclose([min(pct), bound],max(values),atol=1e-8)
    assert tuple(ids)==(1,1,0) and bound>0
    neutral = np.zeros_like(allowed)
    neutral[:,0] = True
    assert optimize(cost,volume,neutral)[3] == 0.


def verify_calendar(root, seed, stage, days, ids, percent, water):
    for w,world in enumerate(WORLDS):
        cell = Path(f"s{seed}")/stage/world
        keys = ("air","nh4","max_do")
        with np.load(root/"e281_flow_memory"/cell/"baseline.npz") as base:
            keep = np.isin(base["day"],days)
            np.testing.assert_array_equal(base["day"][keep],np.repeat(days,5))
            np.testing.assert_array_equal(base["member"][keep],np.tile(np.arange(5),len(days)))
            reference = [base[key][keep] for key in keys]
        run = [v.copy() for v in reference]
        need = np.repeat(ids,5)
        matched = need==0
        for method,project in SOURCES.items():
            with np.load(root/project/cell/f"{method}.npz") as archive:
                assert np.array_equal(archive["day"][keep],np.repeat(days,5))
                np.testing.assert_array_equal(archive["member"][keep],np.tile(np.arange(5),len(days)))
                use = (need==archive["code"][keep]) & ~matched
                for v,key in zip(run,keys):
                    v[use] = archive[key][keep][use]
                matched |= use
        assert matched.all()
        flow,nh,oxygen = run
        base_flow,base_nh,base_oxygen = reference
        computed = [100*(1-flow.sum()/base_flow.sum()),
                    15*((nh>4).sum()-(base_nh>4).sum())/len(nh),
                    15*((oxygen>2).sum()-(base_oxygen>2).sum())/len(nh),
                    nh.mean()-base_nh.mean()]
        np.testing.assert_allclose(computed,[percent[w],*water[w]],atol=1e-9,rtol=0)


def evaluate(root, seed, stage):
    folder = root/PROJECT/f"s{seed}"
    proposed = pd.read_csv(folder/f"proposal_days_{stage}.csv")
    daily = pd.read_csv(folder/f"proposal_metrics_{stage}.csv")
    actual = by_date(read_tables(root,seed,stage,False))
    n = 20 if stage in ("early","late") else 12
    days, cost, volume = actual["day"][-n:], actual["cost"][:,-n:], actual["volume"][:,-n:]
    np.testing.assert_array_equal(days,proposed.day)
    assert (proposed.seed==seed).all() and (proposed.stage==stage).all()
    detail = proposed[["stage","seed","day"]].copy()
    rows = []
    lower = {}
    for pool in [*SOURCES, "three_proposals"]:
        methods = list(SOURCES) if pool=="three_proposals" else [pool]
        mask = np.zeros(cost.shape[1:3],bool)
        mask[:,0] = True
        for method in methods:
            mask[np.arange(n), proposed["offered_"+method]] = True
        ids, percent, water, bound = optimize(cost,volume,mask)
        if pool == "three_proposals":
            verify_calendar(root,seed,stage,days,ids,percent,water)
        detail[pool] = ids
        greedy = daily[daily.pool==pool].set_index("world").loc[list(WORLDS)]
        assert bound+1e-6 >= greedy.saving_pct.min()
        lower[pool] = percent.min()
        air_ok = percent.min()>=.5 if stage in ("early","late") else percent.min()>0
        if not air_ok and stage in ("early","late") and bound>=.5-1e-6:
            raise ValueError("period target too close to solver bound")
        for w,world in enumerate(WORLDS):
            rows.append(dict(seed=seed,stage=stage,pool=pool,world=world,saving_pct=percent[w],
                             nh_minutes=water[w,0],do_minutes=water[w,1],mean_nh4=water[w,2],
                             worst_pct=percent.min(),solver_upper_pct=bound,both_pass=air_ok))
    assert lower["three_proposals"]+1e-6 >= max(lower.values())
    return pd.DataFrame(rows), detail


def compare_pools(root, stage, metrics):
    folder = root/PROJECT
    seeds = sorted(metrics.seed.unique())
    upper = metrics.query("pool=='three_proposals' and world=='raw'").set_index("seed")
    rows = []
    for seed in seeds:
        oracle = pd.read_csv(folder/f"s{seed}"/f"opportunity_{stage}.csv").query("options=='full'")
        np.testing.assert_array_equal(sorted(oracle.world),sorted(WORLDS))
        rows.append(dict(seed=seed,stage=stage,
                         proposal_optimum_pct=upper.loc[seed,"worst_pct"],
                         proposal_upper_pct=upper.loc[seed,"solver_upper_pct"],
                         proposal_pass=upper.loc[seed,"both_pass"],
                         full_daily_witness_pct=oracle.saving_pct.min(),
                         full_daily_pass=bool(oracle.strong.all())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=STAGES)
    p.add_argument("seeds",nargs="+",type=int,choices=range(10,15))
    args = p.parse_args()
    probe()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("duplicate seeds")
    periods, schedules = [], []
    for seed in sorted(args.seeds):
        metrics,days = evaluate(args.root,seed,args.stage)
        out = args.root/PROJECT/f"s{seed}"
        save_complete(metrics,out/f"period_proposal_metrics_{args.stage}.csv")
        save_complete(days,out/f"period_proposal_days_{args.stage}.csv")
        periods.append(metrics)
        schedules.append(days)
        print(seed,args.stage,metrics.query("world=='raw'")[["pool","worst_pct","solver_upper_pct"]].round(5).to_string(index=False),flush=True)
    if len(args.seeds)==5:
        save_complete(pd.concat(periods).sort_values(["seed","pool","world"]),
                      args.root/PROJECT/f"period_proposal_metrics_{args.stage}.csv")
        save_complete(pd.concat(schedules).sort_values(["seed","day"]),
                      args.root/PROJECT/f"period_proposal_days_{args.stage}.csv")
        save_complete(compare_pools(args.root,args.stage,pd.concat(periods)),
                      args.root/PROJECT/f"period_proposal_comparison_{args.stage}.csv")
