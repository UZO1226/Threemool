"""Test a fixed interpolation of current airflow in a frozen process model."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e196"))
import follow

choices = follow.choices
WIDTH = 50.


def interpolate(dyn, state, exo, air, frac, prev, member):
    low = WIDTH * np.floor(air / WIDTH)
    w = ((air-low) / WIDTH)[:, None]
    x = np.column_stack((state, exo, frac*low[:,None]/1000., prev/1000.))
    high = x.copy()
    high[:,14:19] = frac*(low[:,None]+WIDTH)/1000.
    left = dyn.predict(x, member)
    right = dyn.predict(high, member)
    return np.clip(state + (left + w*(right-left)), 0, dyn.hi)


@njit
def leaf_changes(x, y, members, offsets, roots, feature, threshold, left, right, leaf):
    counts = np.zeros(len(x), np.int32)
    for i in range(len(x)):
        m = members[i]
        for tree in range(offsets[m*5], offsets[(m+1)*5]):
            root = roots[tree]
            node = root
            while not leaf[node]:
                f = feature[node]
                first = x[i,f] <= threshold[node]
                second = y[i,f] <= threshold[node]
                if first != second:
                    counts[i] += 1
                    break
                node = root + (left[node] if first else right[node])
    return counts


def one_step(out, prefix):
    env, _, _, _, _, _ = choices.load(prefix, 10)
    days = list(dict.fromkeys(d for d,m in env.episodes))
    assert len(days)==40 and len(env.dyn.models)==5 and all(len(row)==5 for row in env.dyn.models)
    records = []
    for day in days:
        d = env.day_data[day]
        zone = d["zone"][:-1]
        prev = np.vstack((zone[:1],zone[:-1]))
        air = zone.sum(axis=1)
        # For an observed zero flow the lower endpoint gets all the weight.
        frac = np.divide(zone, air[:,None], out=d["frac"][:-1].copy(), where=air[:,None]>0)
        st, ex = d["state"][:-1], d["exo"][:-1]
        for m in range(5):
            member = np.full(len(st),m)
            raw = env.dyn.step(st,ex,zone,prev,member)
            sm = interpolate(env.dyn,st,ex,air,frac,prev,member)
            for name, pred in (("raw",raw),("interpolated",sm)):
                err = np.abs(pred-d["state"][1:]).mean(axis=0)
                records.append(dict(day=day, member=m, model=name, nh=err[0], do1=err[2], do2=err[3], do3=err[4]))
    result = pd.DataFrame(records)
    result.to_csv(out/f"mae_{prefix}.csv",index=False)
    mae = result.groupby("model")[["nh","do1","do2","do3"]].mean()
    print(prefix,mae.to_string(),flush=True)


def replay(env, episodes, agent, start, raw_air, raw_state, smooth):
    env.reset(episodes)
    air, states = np.empty_like(raw_air), np.empty_like(raw_state)
    for t in range(env.T):
        active = (start>=0) & (t>=start)
        following = active & (t>start)
        actual = raw_air[:,t].copy()
        actual[following] = choices.old.action_to_air(agent.act_det(env.obs())[:,0])[following]
        frac = env.x["frac"][:,t]
        zone = frac*actual[:,None]
        result = raw_state[:,t].copy()
        if active.any():
            st, ex = env.state[active], env.x["exo"][active,t]
            prev, member = env.prev_zone[active], env.member[active]
            if smooth:
                result[active] = interpolate(env.dyn,st,ex,actual[active],frac[active],prev,member)
            else:
                result[active] = env.dyn.step(st,ex,zone[active],prev,member)
        env.state, env.prev_zone, env.prev_air, env.t = result, zone, actual, t+1
        air[:,t], states[:,t] = actual, result
    return air, states


def run(out, prefix, seed):
    folder = f"p{prefix}_s{seed}"
    dest = out/folder
    dest.mkdir()
    env, _, episodes, policy, _, _ = choices.load(prefix,seed)
    f = pd.read_csv(choices.ROOT/"e194"/(folder+".csv.gz"))
    ids, t = f.episode.to_numpy(), f.t.to_numpy()
    start = np.full(len(episodes),-1)
    start[ids] = t
    tables = []
    for size in follow.SIZES:
        with np.load(choices.ROOT/"e196"/folder/f"actor_{size}.npz") as saved:
            a, st = saved["air"], saved["states"]
        if size=="zero":
            control_air, control_state = a, st
        if size=="ten" and seed==10:
            ref_a, ref_st = replay(env,episodes,policy.agent,start,a,st,False)
            np.testing.assert_array_equal(ref_a,a)
            np.testing.assert_array_equal(ref_st,st)
        sm_a, sm_st = replay(env,episodes,policy.agent,start,a,st,True)
        fixed_air = (np.arange(env.T)<=start[:,None]) | (start[:,None]<0)
        np.testing.assert_array_equal(sm_a[fixed_air],a[fixed_air])
        state_before = (np.arange(env.T)<start[:,None]) | (start[:,None]<0)
        np.testing.assert_array_equal(sm_st[state_before],st[state_before])
        np.savez_compressed(dest/f"{size}.npz", air=sm_a, states=sm_st)
        old, sm = choices.metrics(a,st)[ids], choices.metrics(sm_a,sm_st)[ids]
        if size=="zero":
            base_old, base_sm = old,sm
        # At intervention the two model inputs differ only in the current zone command.
        prior_t = np.maximum(t-1,0)
        state = np.where((t>0)[:,None], control_state[ids,prior_t], env.x["state"][ids,0])
        prev = np.where((t>0)[:,None],control_air[ids,prior_t,None]*env.x["frac"][ids,prior_t],env.x["zone"][ids,0])
        frac = env.x["frac"][ids,t]
        x = np.column_stack((state,env.x["exo"][ids,t],control_air[ids,t,None]*frac/1000,prev/1000))
        y = x.copy()
        y[:,14:19] = a[ids,t,None]*frac/1000
        offs, roots, feat, threshold, left, right, _, leaf, _ = env.dyn.predict.args
        changed = leaf_changes(x,y,env.member[ids],offs,roots,feat,threshold,left,right,leaf)
        for name, delta in (("raw",old-base_old),("interpolated",sm-base_sm)):
            tables.append(f[["episode","day","member","t"]].assign(model=name,size=size,air=delta[:,0],nh=delta[:,1],
                          do=delta[:,3],raw_changed_trees=changed))
    pd.concat(tables,ignore_index=True).to_csv(dest/"events.csv.gz",index=False)
    print(prefix,seed,len(f),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("prefix",type=int,choices=[108,148])
    parser.add_argument("seed",type=int,choices=range(10,15),nargs="?")
    args=parser.parse_args()
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    if args.seed is None:
        one_step(args.out,args.prefix)
    else:
        run(args.out,args.prefix,args.seed)
