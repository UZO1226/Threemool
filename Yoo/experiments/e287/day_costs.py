"""Compare delayed physical effects using the same daily units at both teaching horizons."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e286"))
from profiles import (HistoricalStudy, PROFILES, STARTS, STAGES, WORLDS, choose, copy_env, evaluate,
                      fit_head, park, physical_step, publish, rates, recovery_brake, water_and_air)

PROJECT = "e287_daily_profile_costs"
PREFIXES = ("neutral", "visited")
HORIZONS = ("short", "day")


def head_digest(head):
    h = hashlib.sha256()
    for key in ("mu", "sd", "matrix"):
        h.update(np.ascontiguousarray(head[key]).tobytes())
    return h.hexdigest()


def daily_labels(cost, daily_volume):
    assert cost.shape == (len(daily_volume), 4, 4)
    assert np.isfinite(cost).all() and np.isfinite(daily_volume).all() and (daily_volume >= 0).all()
    delta = cost - cost[:, :1]
    valid = (daily_volume > 0)[:,None]
    saving = np.divide(-100*delta[:,:,0], daily_volume[:,None], where=valid,
                       out=np.zeros(delta.shape[:2]))
    eligible = ((saving > 0) & (delta[:,:,1] <= 0) & (delta[:,:,2] <= 0)
                & (delta[:,:,3] / 95 <= .05))
    eligible[:,0] = True
    weights = softmax(np.where(eligible, saving/.5, -np.inf), axis=1)
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-13)
    assert (weights[~eligible] == 0).all()
    return eligible, weights


def costs(trace):
    air, nh, oxygen = trace.transpose(2,0,1)
    return np.column_stack([.25*air.sum(axis=1), 15*(nh>4.).sum(axis=1),
                            15*(oxygen>2.).sum(axis=1), nh.sum(axis=1)])


def branch_traces(study, env, start):
    for profile in PROFILES:
        branch = copy_env(env)
        guard = recovery_brake(study.forecast)
        trace = []
        for offset in range(env.T-start):
            factor = profile[offset//6] if offset < 12 else 1000
            trace.append(physical_step(study, branch, guard, np.full(len(env.member),factor)))
        yield np.stack(trace,axis=1)


@torch.no_grad()
def collect(root, study, world, prefix, anchor, starts=STARTS):
    if not set(starts).issubset(STARTS) or not starts or prefix not in PREFIXES:
        raise ValueError((prefix, starts))
    env = study.envs[world]
    episodes = park.choices.old.all_episodes(study.dates["fit"],5)
    env.reset(episodes)
    days = np.array([d for d,_ in episodes])
    n = len(days)
    old = root/"e286_paired_profiles"/f"s{study.seed}"
    trace_file = (root/"e281_flow_memory"/f"s{study.seed}/fit"/world/"baseline.npz"
                  if prefix == "neutral" else old/"fit"/world/"soft_actor.npz")
    with np.load(trace_file) as f:
        np.testing.assert_array_equal(f["day"],days)
        np.testing.assert_array_equal(f["member"],env.member)
        reference = np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
        ids_old = f["profile"] if prefix == "visited" else np.zeros((n,7),dtype=int)
    with np.load(old/f"training_{world}.npz") as f:
        older_cost = f["outcomes"].reshape(len(STARTS), n, 4, 4)
        np.testing.assert_array_equal(f["day"],np.tile(days,len(STARTS)))
        np.testing.assert_array_equal(f["member"],np.tile(env.member,len(STARTS)))
        np.testing.assert_array_equal(f["step"],np.repeat(STARTS,n))
    history = np.zeros(n)
    output = {k: [] for k in ("day","member","step","hidden","short","day_cost","volume")}
    guard = recovery_brake(study.forecast)
    for t in range(env.T):
        if t in STARTS:
            hidden = study.head.hidden(env.obs())
            ids = choose(anchor, hidden) if prefix=="visited" else np.zeros(n,dtype=int)
            np.testing.assert_array_equal(ids, ids_old[:,t//12])
        if t in starts:
            short, end = [], []
            for option, trace in enumerate(branch_traces(study, env, t)):
                crop = trace[:,:24]
                if prefix == "neutral":
                    if option == 0:
                        np.testing.assert_array_equal(trace, reference[:,t:])
                    np.testing.assert_allclose(water_and_air(crop), older_cost[t//12,:,option],rtol=0,atol=1e-9)
                short.append(costs(crop))
                end.append(costs(trace))
            short, end = np.stack(short,axis=1), np.stack(end,axis=1)
            if t == STARTS[-1]:
                np.testing.assert_array_equal(short,end)
            volume = history + end[:,0,0]
            if prefix == "neutral":
                np.testing.assert_allclose(volume,.25*reference[:,:,0].sum(axis=1),rtol=0,atol=1e-9)
            for key, val in dict(day=days,member=env.member.copy(),step=np.full(n,t),hidden=hidden,
                                 short=short, day_cost=end, volume=volume).items():
                output[key].append(val)
        physical = physical_step(study,env,guard,rates(ids,t))
        np.testing.assert_array_equal(physical,reference[:,t])
        history += .25*physical[:,0]
    return {key: np.concatenate(val) for key,val in output.items()}


def validate_pair(a,b):
    for key in ("day","member","step"):
        np.testing.assert_array_equal(a[key],b[key])
    opening = a["step"] == 0
    assert opening.any()
    for key in ("hidden","short","day_cost","volume"):
        np.testing.assert_array_equal(a[key][opening],b[key][opening])


def learn(root,study):
    old = root/"e286_paired_profiles"/f"s{study.seed}"/"head_soft_actor.npz"
    with np.load(old) as source:
        anchor = dict(source)
    digest = head_digest(anchor)
    data = {prefix: [] for prefix in PREFIXES}
    for world in WORLDS:
        pair = []
        for prefix in PREFIXES:
            path = study.out/f"training_{world}_{prefix}.npz"
            if not path.is_file():
                new = collect(root,study,world,prefix,anchor)
                publish(path,**new,anchor_digest=digest)
            with np.load(path) as source:
                d = dict(source)
            assert d.pop("anchor_digest").item() == digest
            assert len(d["day"]) == 420 and set(d["day"]) == set(study.dates["fit"])
            pair.append(d)
            data[prefix].append(d)
            print(study.seed, world, prefix, "training paths verified", flush=True)
        validate_pair(*pair)
    heads = {}
    for prefix, parts in data.items():
        d = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        for horizon in HORIZONS:
            method = prefix+"_"+horizon
            eligible, weights = daily_labels(d["short" if horizon=="short" else "day_cost"],d["volume"])
            head = fit_head(d["hidden"],weights)
            publish(study.out/f"head_{method}.npz",**head)
            publish(study.out/f"targets_{method}.npz",eligible=eligible,weights=weights,day=d["day"],
                    step=d["step"],member=d["member"],world=np.repeat(WORLDS,420))
            heads[method] = head
    return heads
