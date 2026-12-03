"""Run a guarded midpoint request at the single 45-minute fork."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e623 import recovery_step as step
from e625 import first

pi = step.pi
PROJECT = "e641_guarded_midpoint"
SIGNALS = ["actor_request", "pi_request", "mid_request", "post_guard", "low", "high", "sent"]


def source(root, seed, stage, world, decisions):
    suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
    with np.load(root/first.prefix.PROJECT/suffix) as f:
        days, member, code = f["day"], f["member"], f["code"]
        masks, raw, neutral = f["masks"], f["original"], f["neutral"]
    idx = pd.MultiIndex.from_arrays([days,member],names=first.ID)
    g = decisions.get_group((seed,stage,world)).set_index(first.ID).loc[idx]
    rr = np.arange(len(code))
    t = np.where(code,15+6*((code-1)//3),0)
    ranks = g[["low_rank","high_rank"]].to_numpy()
    flow = raw[:,rr,t,0].T
    ends = flow[rr[:,None],ranks]
    np.testing.assert_array_equal(ends,np.column_stack((flow.min(axis=1),flow.max(axis=1))))
    np.testing.assert_array_equal(ends[:,0]<ends[:,1],g.live)
    bits = masks[rr[:,None],ranks] % 4
    with np.load(root/"e416_four_flow_choices"/suffix) as f:
        for k,v in (("day",days),("member",member),("code",code)):
            np.testing.assert_array_equal(f[k],v)
        actions, paths = f["actions"],f["paths"]
    expected = []
    for side in (0,1):
        mask = bits[:,side].copy()
        for j in (2,3):
            width = 1 << j
            choices = actions[width-1+mask,rr]
            mask += width*((choices[:,0]!=choices[:,1]) & (choices[:,1]==choices[:,4]) & (code>0))
        trace = paths[mask,rr]
        same = np.arange(120)[None,:] <= t[:,None]
        np.testing.assert_array_equal(trace[same],raw[ranks[:,side],rr][same])
        expected.append(trace)
    np.testing.assert_array_equal(expected[0][~g.live],expected[1][~g.live])
    return days,member,code,bits,ends,np.stack(expected),neutral


def simulate(study, stage, world, code, bits, ends, side, *, high_at_60=None):
    start = np.where(code,12+6*((code-1)//3),200)
    signal = np.full((len(code),len(SIGNALS)),np.nan)
    full_goal = np.zeros(len(code))
    base_flow = np.zeros(len(code))
    permitted = np.zeros_like(ends)

    def switch(t, obs, history, base, goal, candidate, accepted):
        use = (start==t) & (candidate<base)
        for j in (0,1):
            at = start+2+j==t
            col = int(side=="high")
            high = (bits[:,col] & (1<<j)) != 0
            use[at] = np.where(high[at],candidate[at]>base[at],candidate[at]<base[at])
        if high_at_60 is not None:
            at60 = start+4==t
            use[at60] = (candidate[at60]>base[at60]) if high_at_60 else (candidate[at60]<base[at60])
        at = start+3==t
        full_goal[at] = pi.limits(base[at],goal[at],"both")
        base_flow[at] = base[at]
        feasible = np.where(accepted[at],candidate[at],base[at])
        lower = np.minimum(base[at],feasible)
        higher = np.maximum(base[at],feasible)
        permitted[at] = np.where((bits[at] & 2)!=0,higher[:,None],lower[:,None])
        np.testing.assert_array_equal(permitted[at],ends[at])
        return use

    def midpoint(t, env, obs, actor, command, guard):
        rows = np.flatnonzero(start+3==t)
        if not len(rows):
            return command
        actor_air = pi.old.action_to_air(actor[rows])
        target = pi.request_for(full_goal[rows],base_flow[rows],actor.dtype)
        target = np.where(full_goal[rows]!=base_flow[rows],target,actor[rows])
        target_air = pi.old.action_to_air(target)
        mid = (actor_air+target_air)/2
        request = actor.copy()
        request[rows] = pi.old.air_to_action(mid).astype(actor.dtype)
        adjusted,_ = guard(obs,request,env)
        guarded = pi.old.action_to_air(adjusted[rows])
        low, high = permitted[rows].T
        np.testing.assert_array_equal(pi.old.action_to_air(command[rows]),low)
        active = (low<high) & (guarded>=low) & (guarded<=high)
        command[rows[active]] = adjusted[rows[active]]
        signal[rows] = np.column_stack((actor_air,target_air,pi.old.action_to_air(request[rows]),
                          guarded,low,high,pi.old.action_to_air(command[rows])))
        return command

    trace,_ = pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                          recovery_switch=switch,after_command=midpoint if side=="mid" else None)
    return trace,signal


def verify(trace, signal, code, ends, refs):
    t = np.where(code,15+6*((code-1)//3),120)
    before = np.arange(120)[None,:] < t[:,None]
    np.testing.assert_array_equal(trace[before],refs[0][before])
    np.testing.assert_array_equal(trace[before],refs[1][before])
    rr = np.flatnonzero(code)
    assert np.isfinite(trace).all() and np.isnan(signal[code==0]).all() and np.isfinite(signal[rr]).all()
    actor,target,request,guarded,lo,hi,sent = signal[rr].T
    np.testing.assert_array_equal(np.stack((lo,hi),axis=1),ends[rr])
    np.testing.assert_allclose(request,(actor+target)/2,atol=.001,rtol=0)
    np.testing.assert_array_equal(sent,np.where((guarded>=lo)&(guarded<=hi)&(lo<hi),guarded,lo))
    np.testing.assert_array_equal(trace[rr,t[rr],0],sent)
    for i in (0,1):
        match = rr[sent==ends[rr,i]]
        np.testing.assert_array_equal(trace[match],refs[i,match])


def run(root, seeds, pilot):
    decisions = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(first.KEY)
    for seed in seeds:
        study = pi.HistoricalStudy(seed,root/PROJECT)
        pi.calendar_windows(study,("fit","check"))
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                days,members,code,bits,ends,refs,off = source(root,seed,stage,world,decisions)
                np.testing.assert_array_equal(days,np.repeat(study.dates[stage],5))
                if pilot:
                    for i,side in enumerate(("low","high")):
                        replay,_ = simulate(study,stage,world,code,bits,ends,side)
                        np.testing.assert_array_equal(replay,refs[i])
                dest = study.out/f"{stage}_{world}.npz"
                if dest.exists() and not pilot:
                    with np.load(dest) as f:
                        for name,value in (("day",days),("member",members),("code",code),("ends",ends)):
                            np.testing.assert_array_equal(f[name],value)
                        trace,signal = f["trace"],f["signals"]
                else:
                    trace,signal = simulate(study,stage,world,code,bits,ends,"mid")
                verify(trace,signal,code,ends,refs)
                if not dest.exists() or pilot:
                    pi.publish(dest,day=days,member=members,code=code,ends=ends,trace=trace,signals=signal)
                print(seed,stage,world,"verified",flush=True)
                if pilot:
                    return


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,[a.seed] if a.seed is not None else range(10,15),a.pilot)
