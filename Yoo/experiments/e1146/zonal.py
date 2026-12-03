"""Compare four fixed forecasts of zonal shares on the same neutral transitions."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1135'))
import masked

base=masked.base
OUT=Path(os.getenv('E1146_OUT',base.ROOT/'e1146'))
MODES=('last','mean','window','day')


def mean_profiles(env,days):
    profiles=np.stack([env.day_data[d]['frac'] for d in days])
    avg=np.empty_like(profiles)
    for held in np.array_split(np.arange(len(days)),3):
        train=np.setdiff1d(np.arange(len(days)),held)
        assert len(train)==54 and len(held)==27
        avg[held]=profiles[train].mean(0)
    assert np.isfinite(avg).all() and (avg>=0).all()
    return avg


def prepare(env,ids,mode,calendar,avg):
    branch=masked.prepare_branch(env,ids,'persist',calendar)
    t=env.t
    if mode=='mean':
        date_ids=[calendar.index[env.episodes[i][0]] for i in ids]
        branch.x['frac'][:,t:]=avg[date_ids,t:]
    elif mode in ('window','day'):
        end=t+12 if mode=='window' else None
        branch.x['frac'][:,t:end]=env.x['frac'][ids,t:end]
    elif mode!='last':
        raise ValueError(mode)
    return branch


def verify(env,calendar,avg):
    ids=np.arange(3)
    t=env.t
    # Mutate only a copied branch's future and check all allowed read intervals.
    changed=base.scenario(env,ids)
    changed.x['frac'][:,t:]+=0.19
    changed.x['exo'][:,t+1:]+=500.
    for mode in MODES:
        clean=prepare(env,ids,mode,calendar,avg)
        modified=prepare(changed,ids,mode,calendar,avg)
        delta=np.zeros_like(clean.x['frac'])
        if mode in ('window','day'):
            delta[:,t:t+12 if mode=='window' else None]=0.19
        np.testing.assert_allclose(modified.x['frac']-clean.x['frac'],delta,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(clean.x['exo'],modified.x['exo'])


def run(fit,smoke):
    env,floor,fb=base.setup()
    calendar=masked.Calendar(env)
    model,digest=base.REF.load_dynamics(env,fit)
    days=calendar.days
    avg=mean_profiles(env,days)
    with np.load(base.ROOT/f'e1135/train_{fit}.npz') as a,np.load(base.ROOT/f'e1136/train_{fit}.npz') as b:
        for file in (a,b):
            np.testing.assert_array_equal(file['day'],days)
            assert file['digest'].item()==digest
        endpoints=(a['scores'][:,2],b['scores'][:,0])
    active=days[:1] if smoke else days
    obs=env.reset([(d,m) for d in active for m in calendar.members])
    ids=np.arange(len(obs))
    stages=[]
    for j in range(6):
        for _ in range(12):
            base.advance(env,fb,1.,floor)
        verify(env,calendar,avg)
        scores=[]
        for mode in MODES:
            if mode in ('last','day') and not smoke:
                scores.append(endpoints[mode=='day'][j])
                continue
            branch=prepare(env,ids,mode,calendar,avg)
            v=base.forecast(branch,ids,[model],fb,floor)[1]
            if mode in ('last','day'):
                np.testing.assert_array_equal(v,endpoints[mode=='day'][j,:len(ids)])
            scores.append(v)
        stages.append(scores)
    if not smoke:
        OUT.mkdir(parents=True,exist_ok=True)
        tmp=OUT/f'fit_{fit}.part.npz'
        np.savez_compressed(tmp,day=days,member=calendar.members,modes=MODES,digest=digest,scores=stages)
        tmp.replace(OUT/f'fit_{fit}.npz')
    print('verified',fit,'days',len(active),'stages',len(stages),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('fit',type=int,choices=base.OLD)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    run(args.fit,args.smoke)
