"""Measure achievable savings when only the 45-minute dose changes."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e541 import dose
from e542 import space

ceiling, bound, pi = space.ceiling, space.bound, dose.pi
PROJECT = "e543_first_dose"
GAINS = {"full": 1., "half": .5, "return": 0.}
BITS = list(product(range(2), repeat=2))
measure = bound.edit.info.assign.raw.measures


def forced_masks(state, original):
    masks = np.tile(original, (4, 1))
    for r in np.flatnonzero(state["neighbors"]):
        for j, bits in enumerate(BITS):
            prefix = int(state["at45"][r]) % 4
            for slot, bit in enumerate(bits, 2):
                prefix = dose.allowed_action(bit, (), int(state["parent"][r]), prefix, slot)
            masks[j,r] = prefix
    return masks


def roll(study, stage, world, code, start, supported, mask, gain):
    def weight(t):
        return np.where(supported & (t == start+3), gain, 1.)

    def switch(t, obs, log, base, goal, candidate, accepted):
        slot = t-start-2
        high = (mask & (1 << np.clip(slot,0,3))) != 0
        return ((slot == -2) & (candidate < base)) | (
            (slot >= 0) & (slot < 4) & np.where(high,candidate > base,candidate < base))

    trace, audit = pi.simulate(study, world, study.dates[stage], code, "both", initial_pulse=False,
                               recovery_weight=weight, recovery_switch=switch)
    base, goal, candidate = audit.transpose(2,0,1)
    for t in range(120):
        active = t >= start
        delta = np.clip(goal[:,t]-base[:,t], -pi.LIMIT, pi.LIMIT)
        wanted = base[:,t] + delta
        w = weight(t)
        wanted = np.where(w == 1., wanted, base[:,t]+w*(wanted-base[:,t]))
        diff = candidate[:,t]-base[:,t]
        choose = ((diff > 0) & (candidate[:,t] <= wanted)) | ((diff < 0) & (candidate[:,t] >= wanted))
        choose &= switch(t,None,None,base[:,t],None,candidate[:,t],None)
        np.testing.assert_array_equal(trace[active,t,0], np.where(choose,candidate[:,t],base[:,t])[active])
    return trace


def verify_live(study, stage, world, code, start, state, initial, gain, expected):
    """Apply the sensor program during simulation, independently of branch lookup."""
    supported = state["neighbors"] > 0
    picks = initial.copy()

    def switch(t, obs, log, base, goal, candidate, accepted):
        at45 = t == start+3
        picks[at45] = state["at45"][at45]
        for slot, col in ((2,"rule60"),(3,"rule75")):
            rows = np.flatnonzero(supported & (t == start+slot+2))
            if not len(rows):
                continue
            change = dose.policies.fb.water(obs[rows]).astype(float) - log[-2][rows,1:].astype(np.float32).astype(float)
            signs = (change[:,0],-change[:,1],log[-2][rows,0]-log[-1][rows,0])
            for i,r in enumerate(rows):
                picks[r] = dose.policies.command(int(state["parent"][r]),int(picks[r]) % (1 << slot),
                                                 slot,int(state[col][r]),tuple(v[i] for v in signs)).item()
        slot = t-start-2
        high = (picks & (1 << np.clip(slot,0,3))) != 0
        return ((slot == -2) & (candidate < base)) | (
            (slot >= 0) & (slot < 4) & np.where(high,candidate > base,candidate < base))

    trace,_ = pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                          recovery_switch=switch,recovery_weight=lambda t: np.where(supported & (t == start+3),gain,1.))
    np.testing.assert_array_equal(trace,expected)


def map_rules(paths, masks, start, state):
    rows = np.arange(len(start))
    arms = np.zeros((len(ceiling.FLAGS),len(rows)),int)
    for r in rows[state["neighbors"] > 0]:
        for j, flags in enumerate(ceiling.FLAGS):
            prefix = int(state["at45"][r]) % 4
            for slot, flag in enumerate(flags, 2):
                options = np.flatnonzero(masks[:,r] % (1 << slot) == prefix)
                k = start[r]+slot+1
                sample = paths[options[0],r,:k+1]
                for i in options[1:]:
                    np.testing.assert_array_equal(sample,paths[i,r,:k+1])
                air, nh, oxygen = sample[-2:].T
                nh,oxygen = [v.astype(np.float32).astype(float) for v in (nh,oxygen)]
                obs = nh[1]-nh[0],oxygen[0]-oxygen[1],air[0]-air[1]
                rule = state["rule60" if slot == 2 else "rule75"][r] if flag == "keep" else (flag == "high")
                prefix = dose.allowed_action(int(rule),obs,int(state["parent"][r]),prefix,slot)
            arms[j,r] = np.flatnonzero(masks[:,r] == prefix)[0]
    return arms


def world_data(root, study, seed, stage, world):
    case = list(bound.edit.info.read(root,seed,stage,world,masks=np.arange(16)))
    folder = f"s{seed}"
    day, member, code, initial, state, original, baseline = dose.program(root,folder,stage,world)
    for a,b in zip(case[:3],(day,member,code)):
        np.testing.assert_array_equal(a,b)
    start = np.where(code,12+6*((code-1)//3),120)
    rows = np.arange(len(code))
    masks = forced_masks(state,original)
    full = case[5][masks,rows]
    before = np.arange(120)[None,:] < start[:,None]+3
    supported = state["neighbors"] > 0
    paths, arms, live = [], [], []
    for name,gain in GAINS.items():
        if gain == 1.:
            current = full
        else:
            current = []
            for i,mask in enumerate(masks):
                dst = study.out/f"{stage}_{world}_{name}_{i}.npz"
                if dst.exists():
                    with np.load(dst) as f:
                        for k,v in (("day",day),("member",member),("code",code),("mask",mask)):
                            np.testing.assert_array_equal(f[k],v)
                        tr = f["trace"]
                else:
                    tr = roll(study,stage,world,code,start,supported,mask,gain)
                    pi.publish(dst,day=day,member=member,code=code,mask=mask,trace=tr)
                np.testing.assert_array_equal(tr[before],full[i][before])
                np.testing.assert_array_equal(tr[~supported],baseline[~supported])
                current.append(tr)
            current = np.stack(current)
        indices = map_rules(current,masks,start,state)
        tr = current[indices[0],rows]
        if name == "full":
            np.testing.assert_array_equal(tr,baseline)
            np.testing.assert_array_equal(masks[indices[0],rows],original)
        if seed == 10 and stage == "fit" and world == "raw" and gain != 1.:
            verify_live(study,stage,world,code,start,state,initial,gain,tr)
        idx = rows[supported]
        k = start[idx]+3
        diff45 = int(np.count_nonzero(tr[idx,k,0] != baseline[idx,k,0]))
        for end in (95,120):
            off = measure(case[6][:,:end])
            delta = (measure(tr[:,:end])-off).mean(0)
            pct = -100*delta[0]/off[:,0].mean()
            safe = (delta[1:] <= np.array([0.,0.,.05])+1e-9).all()
            live.append(dict(seed=seed,stage=stage,world=world,gain=name,end=end,
                             changed45=diff45,saving=pct,nh=delta[1],do=delta[2],mean_nh=delta[3],
                             water=safe,half=safe and pct >= .5-1e-9))
        arms.extend(indices+len(paths))
        paths.extend(current)
    case[5] = np.stack(paths)
    costs = []
    for end in (95,120):
        off = measure(case[6][:,:end])
        delta = np.stack([measure(tr[:,:end])-off for tr in paths],axis=1)
        delta[:,:,0] *= 100/off[:,0].mean()
        costs.append(delta/len(rows))
    case[4] = np.stack(costs,axis=2)
    canon = np.tile(np.arange(len(paths))[:,None],(1,len(rows)))
    for j in range(len(paths)):
        for i in range(j):
            same = np.all(case[5][i] == case[5][j],axis=(1,2))
            canon[j,same] = np.minimum(canon[j,same],i)
    return case, canon[np.stack(arms),rows], live


def run(root,seed,pilot):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    old = pd.read_csv(HERE.parent/"e539"/"bounds.csv").query("mode=='both' and seed==@seed").set_index(["stage","shared"])
    width = len(ceiling.FLAGS)
    groups = {k:list(range(i*width,(i+1)*width)) for i,k in enumerate(GAINS)}
    groups["combined"] = list(range(3*width))
    bounds, individuals, witnesses, live = [], [], [], []
    for stage in ("fit","check"):
        cases,arms = [],[]
        for world in bound.edit.WORLDS:
            case,arm,metrics = world_data(root,study,seed,stage,world)
            cases.append(case)
            arms.append(arm)
            live.extend(metrics)
            print(seed,stage,world,"45-minute prefixes, physical flows and downstream observations verified",flush=True)
            if pilot:
                return
        for a,b in zip(cases[0][:3],cases[1][:3]):
            np.testing.assert_array_equal(a,b)
        values = {}
        for mode,ids in groups.items():
            shared, common = space.selection.evaluate(cases,arms,ids,True)
            singles = [space.independent(c,a,ids) for c,a in zip(cases,arms)]
            separate = min(v for v,_ in singles)
            assert shared <= separate+2e-7
            for world,c,(v,route) in zip(bound.edit.WORLDS,cases,singles):
                data = dict(seed=seed,stage=stage,world=world,mode=mode,water=route is not None)
                if route is not None:
                    data.update(ceiling.details(c,route))
                    np.testing.assert_allclose(v,min(data["pct_day"],data["pct_total"]),rtol=0,atol=2e-7)
                individuals.append(data)
            separate_route = np.stack([r for _,r in singles],axis=1) if np.isfinite(separate) else None
            for shared_flag,v,route in ((True,shared,common),(False,separate,separate_route)):
                key = dict(seed=seed,stage=stage,mode=mode,shared=shared_flag)
                values[mode,shared_flag] = v
                bounds.append(dict(**key,water=route is not None,saving=v if np.isfinite(v) else np.nan,half=v>=.5-1e-8))
                if route is not None:
                    np.testing.assert_allclose(bound.audit([(c,) for c in cases],route,False),v,rtol=0,atol=2e-7)
                    witnesses.extend(dict(**key,day=d,member=m,raw=a,refit=b)
                                     for d,m,(a,b) in zip(*cases[0][:2],route))
                if mode == "full":
                    ref = old.loc[stage,shared_flag]
                    assert ref.water == np.isfinite(v)
                    if ref.water:
                        np.testing.assert_allclose(ref.saving,v,rtol=0,atol=2e-7)
                if mode == "combined":
                    assert all(values[k,shared_flag] <= v+2e-7 for k in GAINS)
    for name,records in (("bounds",bounds),("individual",individuals),("witness",witnesses),("live",live)):
        pd.DataFrame(records).to_csv(study.out/f"{name}.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    if args.seed is None:
        for name in ("bounds","individual","witness","live"):
            d = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name == "bounds":
                d.pivot(index=["seed","mode","shared"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
    else:
        run(args.root,args.seed,args.pilot)
