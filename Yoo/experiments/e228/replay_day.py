"""Compare common feedback schedules and carry archived terminal states across midnight."""
from pathlib import Path
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e225"))
import feedback_pairs as f
from shared_schedule import metrics


def simulate(env, floor, model, scales, feedback=True, record=False):
    """Advance a batch of day/member episodes by each of their proposed schedules."""
    n, k, blocks = scales.shape
    assert blocks == 8 and n == len(env.member)
    ep = np.repeat(np.arange(n), k)
    member = env.member[ep]
    state, prev = env.state[ep], env.prev_zone[ep]
    trace = []
    for t in range(95):
        exo = env.x["exo"][ep,t]
        mul = scales[:,:,t//12].ravel()
        if feedback:
            flow = f.command(model,state,exo,mul,floor)
        else:
            flow = env.x["air"][ep,t] * mul
            if not record:
                flow = np.maximum(flow, floor[np.searchsorted(f.BINS,state[:,0].astype(np.float32))])
        air = f.park.action_to_air(f.park.air_to_action(flow))
        zone = air[:,None]*env.x["frac"][ep,t]
        state = env.dyn.step(state,exo,zone,prev,member)
        prev = zone
        trace.append(np.stack([air,state[:,0],state[:,2:].max(1)],axis=-1))
    return (np.stack(trace,axis=1).reshape(n,k,95,3),
            state.reshape(n,k,-1),prev.reshape(n,k,-1))


def library(w):
    p = pd.read_csv(HERE/"pilot.csv", float_precision="round_trip").query("world==@w")
    cols = [f"b{i}" for i in range(8)]
    a,b = [p[p.source==key] for key in ("free","fixed")]
    np.testing.assert_array_equal(a.day,b.day)
    free, fixed = a[cols].to_numpy(), b[cols].to_numpy()
    assert np.all(fixed[:,-1] == 1)
    restored = free.copy()
    restored[:,-1] = 1
    return np.vstack([np.ones(8),free,fixed,restored]), np.array([""]+a.day.tolist()*3)


def bank(root, w, shard, smoke=False):
    dates,env,floor = f.inputs(root,w)
    eps = [(d,m) for d in dates[shard::2] for m in range(5)]
    if smoke:
        eps = eps[:5]
    env.reset(eps)
    model = joblib.load(root/"e225/feedback.joblib")
    factors, source = library(w)
    scales = np.broadcast_to(factors, (len(eps),*factors.shape))
    hist, _, _ = simulate(env,floor,model,scales[:,:1] if smoke else scales)
    with np.load(root/f"e225/{w}/fixed100_{shard}.npz") as z:
        np.testing.assert_allclose(hist[:,0],z["trace"][:len(eps)],rtol=0,atol=1e-8)
    if smoke:
        return
    out = root/"e228"/w
    out.mkdir(parents=True,exist_ok=True)
    dest = out/f"bank{shard}.npz"
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp,day=[d for d,_ in eps],member=env.member,source=source,
                        scales=factors,values=metrics(hist),terminal=hist[:,:,-1,1])
    tmp.replace(dest)
    print(w,shard,len(eps),len(factors),"candidate trajectories complete",flush=True)


def carry(env, state, prev, eps, data, keep, following):
    """Bridge from 23:57 to 00:12 and retain the next 24 post-command measurements."""
    state, prev = state[keep,0].copy(), prev[keep,0].copy()
    next_data = [data[following[d]] for d,_ in np.array(eps,dtype=object)[keep]]
    x = {k:np.stack([r[k] for r in next_data]) for k in ("exo","air","frac")}
    saved = []
    for t in range(-1,24):
        if t == -1:
            ex,air,frac = (env.x[k][keep,95] for k in ("exo","air","frac"))
        else:
            ex,air,frac = (x[k][:,t] for k in ("exo","air","frac"))
        zone = f.park.action_to_air(f.park.air_to_action(air))[:,None]*frac
        state = env.dyn.step(state,ex,zone,prev,env.member[keep])
        prev = zone
        saved.append(np.c_[state[:,0],state[:,2:].max(1)])
    return np.stack(saved,axis=1)


def history(root,w):
    # The historical audit uses native sklearn for every transition.
    dates,env,floor = f.inputs(root,w,exact=True)
    _,data = f.dataset(root)
    eps = [(d,m) for d in dates for m in range(5)]
    env.reset(eps)
    following = {d:(pd.Timestamp(d)+pd.Timedelta(days=1)).date().isoformat() for d in dates}
    keep = np.array([following[d] in dates for d,_ in eps])
    assert keep.any()
    # Check the persisted time coordinate on both sides of each bridge.
    times = pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")["data"].index
    quarter = pd.Timedelta(minutes=15)
    for d in dates:
        stamps = times[times.normalize() == pd.Timestamp(d)]
        assert len(stamps) == 96 and ((stamps[1:] - stamps[:-1]) == quarter).all()
        if following[d] in dates:
            next_start = times[times.normalize() == pd.Timestamp(following[d])][0]
            assert next_start - stamps[-1] == quarter
        clock = (stamps.hour*60 + stamps.minute)*2*np.pi/1440
        np.testing.assert_allclose(data[d]["exo"][:,2:4],np.c_[np.sin(clock),np.cos(clock)],atol=1e-7)
    member_plans, common_plans = {}, {}
    old_a, old_b = {}, {}
    for m in range(5):
        with np.load(root/f"e223/{w}/m{m}_g16.npz") as z:
            for d,s,t in zip(z['day'],z['best'],z['chosen']):
                member_plans[d,m],old_a[d,m]=s,t[:,:3]
    for shard in range(2):
        with np.load(root/f"e224/{w}/common{shard}.npz") as z:
            for d,s,t in zip(z['day'],z['selected'],z['trace']):
                common_plans[d]=s
                for m in range(5):
                    old_b[d,m]=t[m]
    ones = np.ones((len(eps),1,8))
    out = root/'e228'/w
    out.mkdir(parents=True,exist_ok=True)
    raw = dict(day=np.array([d for d,m in eps]),member=env.member,keep=keep)
    cases = [("record",ones,None)]
    for name,plans,archive in (('e223',[member_plans[e] for e in eps],old_a),
                               ('e224',[common_plans[d] for d,m in eps],old_b)):
        a = np.array(plans)[:,None,:]
        b = a.copy()
        b[:,:,-1] = 1
        raw[name+'_scales'] = a[:,0]
        cases.extend([(name,a,archive),(name+'_restore',b,None)])
    for name,scales,archive in cases:
        hist,state,prev = simulate(env,floor,None,scales,feedback=False,record=name=='record')
        trace = hist[:,0]
        if archive is not None:
            np.testing.assert_allclose(trace,np.stack([archive[e] for e in eps]),rtol=0,atol=1e-7)
        if name.endswith('_restore'):
            np.testing.assert_allclose(trace[:,:84],raw[name.removesuffix('_restore')][:,:84],rtol=0,atol=1e-8)
        raw[name] = trace
        raw[name+'_next'] = carry(env,state,prev,eps,data,keep,following)
    with np.load(root/f'e217/early/{w}/record/record.npz') as z:
        ix = dict(zip(zip(z['day'],z['member']),range(len(z['day']))))
        idx = [ix[e] for e in eps]
        np.testing.assert_allclose(raw['record'],np.stack([z[k][idx] for k in ('air','nh4','max_do')],axis=-1),atol=1e-7,rtol=0)
    np.savez_compressed(out/'history.npz',**raw)
    print(w,'native replay, adjacent pairs',keep.sum()//5,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('world',choices=('raw','refit'))
    p.add_argument('job',choices=('history','bank0','bank1','smoke'))
    a=p.parse_args()
    if a.job=='history':
        history(a.root,a.world)
    else:
        bank(a.root,a.world,int(a.job=='bank1'),a.job=='smoke')
