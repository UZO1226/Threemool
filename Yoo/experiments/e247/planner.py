"""Evaluate finite-horizon constrained shooting on a held-out ensemble member."""
from copy import copy
from pathlib import Path
import sys
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e244"))
import timing
sys.path.insert(0, str(HERE.parent / "e241"))
from branches import advance

base = timing.base
OUT = base.ROOT / "e247"
LEVELS = np.array([[.9,.9], [1.,1.], [1.1,.9], [.9,1.1]])


def reference(nh, stage):
    return np.where(nh<=.3, 0, 2 if stage else 1)


def forecast(env, model, floor, stage):
    n = len(env.member)
    # Columns per episode are action-major, then the four distinct retained members.
    other = np.delete(np.tile(np.arange(5), (n,1)).ravel(), np.arange(n)*5+env.member).reshape(n,4)
    mb = np.tile(other,(1,4)).ravel()
    ix = np.repeat(np.arange(n),16)
    acts = np.tile(np.repeat(np.arange(4),4),n)
    state, prev = env.state[ix], env.prev_zone[ix]
    h = []
    length = min(24, env.T - env.t)
    for j in range(length):
        t = env.t + j
        exo = env.x["exo"][ix,t]
        scale = LEVELS[acts,int(j>=6)] if j<12 else 1.
        flow = timing.cp.it.limited(model,state,exo,scale,floor)
        air = base.f.park.action_to_air(base.f.park.air_to_action(flow))
        zone = air[:,None]*env.x["frac"][ix,t]
        state = env.dyn.step(state,exo,zone,prev,mb)
        prev = zone
        h.append(np.c_[air,state[:,0],state[:,2:].max(1)])
    scores=base.metrics(np.stack(h,1)).reshape(n,4,4,4).mean(axis=2)
    return scores


def choose(scores, ref):
    ix=np.arange(len(ref))
    base_score=scores[ix,ref]
    ok=(scores[:,:,1]<=base_score[:,None,1]+1e-10)&(scores[:,:,3]<=base_score[:,None,3]+1e-10)
    air=np.where(ok,scores[:,:,0],np.inf)
    best=air.argmin(1)
    return np.where(air[ix,ref]<=air[ix,best]+1e-10,ref,best)


def run(world, split, draw, smoke=False):
    train,dev,planner,floor=base.world(world)
    model=joblib.load(base.ROOT/'e225/feedback.joblib')
    fixed=copy(planner)
    days=train if split=='train' else dev
    if smoke:
        days=days[:1]
    eps=[(d,m) for d in days for m in range(5)]
    for e in (planner,fixed):
        e.reset(eps)
    noise=timing.block_noise(draw,len(days)).repeat(5,0)
    hist=[[],[]]
    proposals=[]; scores=[]; starts=[]
    for t in range(95):
        if t<84 and t%12==0:
            stage=t//12
            ref=reference(planner.state[:,0],stage)
            fixed_action=reference(fixed.state[:,0],stage)
            score=forecast(planner,model,floor,stage)
            action=choose(score,ref)
            starts.append(planner.state.copy())
            proposals.append(np.c_[action,ref,fixed_action])
            scores.append(score)
            if smoke and t==0:
                for arm in range(4):
                    e=copy(planner); e.member=np.arange(5)
                    h=[]
                    for j in range(24):
                        _,trace=advance(e,model,LEVELS[arm,int(j>=6)] if j<12 else 1.,floor)
                        h.append(trace)
                    exact=base.metrics(np.stack(h,1))
                    for m in range(5):
                        np.testing.assert_allclose(score[m,arm],np.delete(exact,m,axis=0).mean(0),rtol=0,atol=1e-9)
        for k,(e,arm) in enumerate(((planner,action),(fixed,fixed_action))):
            scale=LEVELS[arm,int(t%12>=6)]+noise[:,t//12] if t<84 else 1.
            _,trace=advance(e,model,scale,floor)
            hist[k].append(trace)
        if smoke and t==12:
            return
    traces=np.stack([np.stack(a,1) for a in hist])
    path=OUT/f'{world}_{split}_{draw}.npz'
    OUT.mkdir(exist_ok=True)
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,metrics=base.metrics(traces),trace=traces,actions=np.stack(proposals,1),
                        scores=np.stack(scores,1),state=np.stack(starts,1),day=[d for d,m in eps],member=planner.member)
    tmp.replace(path)
    print(path,flush=True)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]),'smoke' in sys.argv[4:])
