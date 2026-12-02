"""Track an achievable airflow change using the two post-shield commands at the current state."""
import argparse
import fcntl
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e344"))
from halves import HistoricalStudy, KEYS, STAGES, WORLDS, calendar_windows, coast, factor, park, publish, recovery_brake

PROJECT = "e345_metered_pulse"
ARMS = ("metered","even","odd","half_request")


def choose_adjusted(residual, change):
    return np.abs(residual + .5 * change) < np.abs(residual - .5 * change)


def probe():
    np.testing.assert_array_equal(choose_adjusted(np.array([0,1,-1,1]), np.array([-2,-2,-2,0])),
                                  [False,True,False,False])
    for changes in ((-4,-1,5,0,-3,7),(7,7,7,7,7,7)):
        residual = 0.
        for t, d in enumerate(changes):
            residual += (int(choose_adjusted(residual,d)) - .5) * d
            assert abs(residual) <= .5 * np.abs(changes[:t+1]).max()


def scaled(actor, scale):
    result = actor.copy()
    for k in np.unique(scale):
        if k != 1000:
            use = scale == k
            result[use] = park.choices.old.scale(actor[use], int(k))
    return result


@torch.no_grad()
def simulate(study, world, dates, codes, arm):
    env = study.envs[world]
    env.reset(park.choices.old.all_episodes(dates, 5))
    guard = recovery_brake(study.forecast)
    n = len(codes)
    residual = np.zeros(n)
    start = 6 * ((codes - 1) // 3)
    steps = []
    log = np.full((n, 12, 4), np.nan)
    for t in range(95):
        obs = env.obs()
        actor = study.agent.act_det(obs)[:,0]
        base, _ = guard(obs, actor, env)
        command = base.copy()
        age = t - start
        active = (codes > 0) & (age >= 0) & (age < 12)
        if active.any():
            scale = factor(codes,t)
            full, _ = guard(obs, scaled(actor,scale), env)
            flow0 = park.action_to_air(base)
            flow1 = park.action_to_air(full)
            delta = .25 * (flow1 - flow0)
            residual[active & (age % 6 == 0)] = 0.
            if arm == "half_request":
                assert np.all((scale + 1000) % 2 == 0)
                half, _ = guard(obs, scaled(actor,(scale + 1000)//2), env)
                command[active] = half[active]
            elif arm != "neutral":
                if arm == "metered":
                    pick = choose_adjusted(residual,delta)
                elif arm == "both":
                    pick = active
                else:
                    assert arm in ("even","odd")
                    pick = age % 2 == int(arm == "odd")
                use = active & pick
                command[use] = full[use]
        _, _, _, _, info = env.step(command)
        air = info["air"]
        np.testing.assert_array_equal(air, park.action_to_air(command))
        if active.any():
            actual = .25 * (air - flow0)
            residual[active] += (actual - delta * .5)[active]
            log[active,age[active]] = np.stack((flow0,flow1,air,residual),axis=1)[active]
        steps.append(np.column_stack((air,env.state[:,0],env.state[:,2:].max(axis=1))))
    return np.concatenate((np.stack(steps,axis=1),coast(study,env,guard)),axis=1), log


def verify(trace, log, codes, neutral, arm):
    assert trace.shape == neutral.shape == (60,120,3) and np.isfinite(trace).all()
    assert np.isnan(log[codes==0]).all() and np.isfinite(log[codes>0]).all()
    for i, code in enumerate(codes):
        start = 6 * ((code - 1)//3) if code else 120
        np.testing.assert_array_equal(trace[i,:start],neutral[i,:start])
        if not code:
            continue
        for offset in (0,6):
            base, full, actual, r = log[i,offset:offset+6].T
            np.testing.assert_array_equal(actual,trace[i,start+offset:start+offset+6,0])
            change = .25 * (full-base)
            np.testing.assert_allclose(r, np.cumsum(.25*(actual-base)-.5*change), atol=1e-8,rtol=0)
            if arm == "metered":
                previous = np.r_[0., r[:-1]]
                which = np.abs(previous + .5*change) < np.abs(previous - .5*change)
                np.testing.assert_array_equal(actual,np.where(which,full,base))
                assert (np.abs(r) <= .5 * np.maximum.accumulate(np.abs(change)) + 1e-8).all()
            if arm in ("even","odd"):
                which = np.arange(6)%2 == int(arm=="odd")
                np.testing.assert_array_equal(actual,np.where(which, full, base))


def run(root, seed):
    probe()
    study = HistoricalStudy(seed,root/PROJECT)
    calendar_windows(study, STAGES)
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in STAGES:
            dates = study.dates[stage]
            for world in WORLDS:
                old = root/"e325_overnight"/f"s{seed}"/stage/world
                folder = study.out/stage/world
                folder.mkdir(parents=True, exist_ok=True)
                with np.load(old/"interleaved.npz") as source, np.load(old/"neutral.npz") as reference:
                    day, member, codes = [source[k] for k in ("day","member","code")]
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    for k in ("day","member"):
                        np.testing.assert_array_equal(source[k],reference[k])
                    neutral = np.stack([reference[k] for k in KEYS], axis=-1)
                for arm in ARMS:
                    dest = folder/(arm+".npz")
                    if dest.exists():
                        with np.load(dest) as saved:
                            for k,x in (("day",day),("member",member),("code",codes)):
                                np.testing.assert_array_equal(saved[k],x)
                            trace,log = saved["trace"],saved["ledger"]
                    else:
                        trace,log = simulate(study,world,dates,codes,arm)
                    verify(trace,log,codes,neutral,arm)
                    if not dest.exists():
                        publish(dest,day=day,member=member,code=codes,trace=trace,ledger=log)
                    print(seed,stage,world,arm,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
