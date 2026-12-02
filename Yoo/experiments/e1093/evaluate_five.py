"""Greedy rollout of four preselected snapshots and the full operating-rule bank."""
import argparse
import joblib
import numpy as np
from five_inputs import T, evaluation, OUT, ROOT, UPDATES, KEEP, rollout

CONDITIONS=('held','dev_raw','dev_refit')


def world(cond,draw=None):
    tr,dev,env,floor=T.base.world('refit' if cond=='dev_refit' else 'raw')
    evaluation.reuse_identical_predictions(env)
    days=tr[81:] if cond=='held' else dev
    eps=[(d,m) for d in days for m in range(5)]
    n=len(tr) if cond=='held' else len(dev)
    return env,floor,eps,n


def noise_for(draw,n,eps):
    return T.p.timing.block_noise(draw,n)[-len(eps)//5:].repeat(5,axis=0)


def bank(cond,draw):
    dest=OUT/f'bank_{cond}_{draw}.npz'
    if dest.exists():return
    env,floor,eps,n=world(cond)
    model=joblib.load(ROOT/'e225/feedback.joblib')
    noise=noise_for(draw,n,eps)
    codes=T.rules.CODES
    parts=[]
    for start in range(0,len(codes),8):
        group=codes[start:start+8]
        env.reset(eps*len(group))
        choices=np.repeat([[int(a) for a in c] for c in group],len(eps),axis=0)
        jitter=np.tile(noise,(len(group),1))
        rows=np.arange(len(choices))
        steps=[]
        for t in range(95):
            if t<84 and t%12==0:
                category=np.where(env.state[:,0]<=.3,0,1 if t==0 else 2)
                act=choices[rows,category]
            factor=T.p.LEVELS[act,int(t%12>=6)]+jitter[:,t//12] if t<84 else 1.
            steps.append(T.p.advance(env,model,factor,floor)[1])
        parts.append(T.base.metrics(np.stack(steps,axis=1)).reshape(len(group),len(eps),4))
    metrics=np.concatenate(parts)
    day,member=map(np.array,zip(*eps))
    with np.load(ROOT/f'e1092/{cond}_{draw}.npz') as z:
        np.testing.assert_array_equal(z['day'],day)
        np.testing.assert_array_equal(z['member'],member)
        for c,m in zip(z['codes'],z['metrics']):
            np.testing.assert_allclose(metrics[codes.index(c)],m,atol=1e-7,rtol=0)
    assert len(set(codes))==64 and np.isfinite(metrics).all()
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,day=day,member=member,codes=codes,metrics=metrics)
    tmp.replace(dest)
    print(cond,draw,'64 rules verified',flush=True)


def evaluate(seed,cond):
    dest=OUT/f'seed{seed}/{cond}.npz'
    if dest.exists():return
    agents=[]
    for u in UPDATES:
        a=T.new('frozen',seed)
        a.load(dest.parent/str(u))
        agents.append(a)
    env,floor,eps,n=world(cond)
    model=joblib.load(ROOT/'e225/feedback.joblib')
    day,member=map(np.array,zip(*eps))
    results=[]
    for draw in evaluation.DRAWS:
        _,hs=rollout(agents,env,model,floor,eps,None,[False]*len(agents),
                     noise=noise_for(draw,n,eps))
        results.append(np.stack([T.base.metrics(h) for h in hs]))
    with np.load(T.OUT/f'seed{seed}/{cond}.npz') as prev:
        for k,v in [('day',day),('member',member),('draws',evaluation.DRAWS)]:
            np.testing.assert_array_equal(prev[k],v)
    assert np.isfinite(results).all()
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,metrics=results,day=day,member=member,
                        updates=UPDATES,keep=KEEP,draws=evaluation.DRAWS)
    tmp.replace(dest)
    print('scored',seed,cond,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['bank','policy'])
    p.add_argument('condition',choices=CONDITIONS)
    p.add_argument('index',type=int)
    a=p.parse_args()
    if a.mode=='bank':bank(a.condition,a.index)
    else:evaluate(a.index,a.condition)
