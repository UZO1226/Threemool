"""Compare policy ranks with uniformly sampled placements having identical fixed points."""
from itertools import permutations
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from darrow_env import Dynamics

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1298_OUT', ROOT/'e1298'))
MODELS = {'legacy':'e30/prepared/surrogate.pkl','mapped':'e35/zone_fix/corrected_surrogate.pkl'}
ARMS = ('none','shield','risk')
REPS = range(8)


def catalogue(n):
    positions = np.arange(n)
    weights = 1 << positions
    groups = {}
    for perm in permutations(range(n)):
        mask = int(np.dot(perm == positions,weights))
        groups.setdefault(mask,[]).append(perm)
    return {mask:np.array(values) for mask,values in groups.items()}


def sample(slots,rep):
    rng = np.random.default_rng(129800+rep)
    result = np.empty_like(slots)
    tables = {n:catalogue(n) for n in (3,4)}
    for t in range(0,95,4):
        block = slots[...,t:t+4]-t
        n = block.shape[-1]
        pos = np.arange(n)
        mask = (block==pos) @ (1 << pos)
        target = result[...,t:t+4]
        for key,choices in tables[n].items():
            rows = mask==key
            target[rows] = t+choices[rng.integers(len(choices),size=rows.sum())]
        np.testing.assert_array_equal(target==t+pos,block==pos)
        np.testing.assert_array_equal(np.sort(target,axis=-1),np.broadcast_to(t+pos,block.shape))
    return result


def replay(model,rep,smoke):
    with np.load(ROOT/'e1287/inputs.npz') as z:
        n = 1 if smoke else 45
        days,state,exo,zone = [z[k][:n] for k in ('days','state','exo','zone')]
    with np.load(ROOT/f'e1297/{model}.npz') as z:
        np.testing.assert_array_equal(z['days'][:n],days)
        source = z['slots'][0,:,:,:n]
        if smoke:
            path = z['quality'][0,:,:,:n].reshape(-1,95,2)
    slots = source if smoke else sample(source,rep)
    day,member = np.indices(slots.shape[:-1])[-2:].reshape(2,-1)
    with np.load(ROOT/f'e1287/{model}.npz') as z:
        np.testing.assert_array_equal(z['days'][:n],days)
        factual = z['factual'][:n]
    dyn = Dynamics(ROOT/MODELS[model])
    s = state[day,0].copy()
    last = zone[day,0]
    counts = np.zeros((len(day),2),dtype=np.int16)
    flat = slots.reshape(-1,95)
    for t in range(95):
        flow = zone[day,flat[:,t]]
        pred = dyn.step(s,exo[day,t],flow,last,member)
        s = np.maximum(0,state[day,t+1]+(pred-factual[day,member,t]))
        last = flow
        q = np.column_stack([s[:,0],s[:,2:].max(axis=1)])
        assert np.isfinite(q).all()
        counts += q>[4,2]
        if smoke:
            np.testing.assert_allclose(q,path[:,t],rtol=0,atol=1e-10)
    if not smoke:
        with (OUT/f'{model}-{rep}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,slots=slots,counts=counts.reshape(*slots.shape[:-1],2))


def report():
    rows, daily, reps = [], [], []
    for model in MODELS:
        with np.load(ROOT/f'e1297/{model}.npz') as src:
            days, blocks, policy = src['days'],src['blocks'],src['quality'][0]
        actual = 15*(policy>[4,2]).sum(-2).mean(axis=(1,3))
        paths=[]
        for rep in REPS:
            with np.load(OUT/f'{model}-{rep}.npz') as z:
                paths.append(15*z['counts'].mean(axis=(1,3)))
        random=np.stack(paths)
        rng=np.random.default_rng(0)
        draws=np.concatenate([rng.choice(ids,(3000,len(ids))) for b in np.unique(blocks)
                              for ids in [np.flatnonzero(blocks==b)]],axis=1)
        for a,arm in enumerate(ARMS):
            for j,key in enumerate(('nh4','max_do')):
                policy_day=actual[a,:,j]
                random_days=random[:,a,:,j]
                diff=policy_day-random_days.mean(0)
                per_rep=(policy_day-random_days).mean(1)
                for rep in REPS:
                    reps.append((model,arm,key,rep,per_rep[rep]))
                for d,day in enumerate(days):
                    daily.append((model,arm,key,day,policy_day[d],random_days[:,d].mean(),diff[d]))
                ci=np.quantile(diff[draws].mean(1),[.025,.975])
                rows.append((model,arm,key,policy_day.mean(),random_days.mean(),diff.mean(),*ci,
                             per_rep.std(ddof=1)/np.sqrt(len(REPS))))
    df=pd.DataFrame(rows,columns='model arm metric policy random difference lo hi mcse'.split())
    df.to_csv(OUT/'effects.csv',index=False,mode='x')
    pd.DataFrame(daily,columns='model arm metric day policy random difference'.split()).to_csv(OUT/'daily.csv',index=False,mode='x')
    pd.DataFrame(reps,columns='model arm metric rep difference'.split()).to_csv(OUT/'replicas.csv',index=False,mode='x')
    print(df.to_string(index=False))


if __name__=='__main__':
    for n in (3,4):
        for mask,v in catalogue(n).items():
            assert len(v)=={0:1,2:1,3:2,4:9}[n-int(mask).bit_count()]
    if sys.argv[1]=='report': report()
    else: replay(sys.argv[1],int(sys.argv[2]),sys.argv[3:]==['smoke'])
