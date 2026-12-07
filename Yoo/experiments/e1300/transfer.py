"""Replay full hourly schedules at original interventions that changed the moved positions."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from darrow_env import Dynamics

ROOT=Path('/home/jio/fcsrl_src/results')
OUT=Path(os.environ.get('E1300_OUT',ROOT/'e1300'))
MODELS={'legacy':'e30/prepared/surrogate.pkl','mapped':'e35/zone_fix/corrected_surrogate.pkl'}
ARMS=('base','target','remainder','full')


def orders(base,shield,used):
    slots=np.repeat(base[None],4,axis=0)
    tags=[]
    for t in range(0,base.shape[-1],4):
        sl=slice(t,t+4)
        b,s=base[...,sl],shield[...,sl]
        pos=np.arange(t,t+b.shape[-1])
        changed_positions=((b==pos)!=(s==pos)).any(-1)
        active=used[...,sl].any(-1)
        target=changed_positions & active
        tags.append(target)
        slots[1,...,sl]=np.where(target[...,None],s,b)
        slots[2,...,sl]=np.where(target[...,None],b,s)
        slots[3,...,sl]=s
    return slots,np.stack(tags,axis=-1)


def run(model,smoke):
    n=1 if smoke else 45
    with np.load(ROOT/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k][:n] for k in ('days','blocks','state','exo','zone')]
    with np.load(ROOT/f'e1297/{model}.npz') as z:
        np.testing.assert_array_equal(z['days'][:n],days)
        base,shield=z['slots'][0,:2,:,:n]
        reference=z['quality'][0,:2,:,:n]
    used=[]
    for seed in range(5):
        with np.load(ROOT/f'e155/main/log_train_v11_fcsrl_s{seed}_shield_1000.npz') as z:
            index={key:i for i,key in enumerate(zip(z['day'],z['member']))}
            assert len(index)==len(z['day'])
            mask=z['used'][[index[d,m] for d in days for m in range(5)]]
            assert np.isin(mask,[0,1]).all()
            used.append(mask.reshape(n,5,95))
    slots,tags=orders(base,shield,np.stack(used))
    np.testing.assert_array_equal(slots[[0,3]],np.stack([base,shield]))
    day,member=np.indices(slots.shape[:-1])[-2:].reshape(2,-1)
    air=zone[day[:,None],slots.reshape(-1,95)]
    for t in range(0,95,4):
        end=min(t+4,95)
        np.testing.assert_allclose(air[:,t:end].sum(1),zone[day,t:end].sum(1),rtol=1e-12)
    dyn=Dynamics(ROOT/MODELS[model])
    with np.load(ROOT/f'e1287/{model}.npz') as z:
        np.testing.assert_array_equal(z['days'][:n],days)
        factual=z['factual'][:n]
    s=state[day,0].copy()
    previous=zone[day,0]
    quality=np.empty((len(s),95,2))
    for t in range(95):
        pred=dyn.step(s,exo[day,t],air[:,t],previous,member)
        s=np.maximum(0,state[day,t+1]+(pred-factual[day,member,t]))
        previous=air[:,t]
        quality[:,t,0],quality[:,t,1]=s[:,0],s[:,2:].max(-1)
    q=quality.reshape(*slots.shape,2)
    assert np.isfinite(q).all()
    np.testing.assert_allclose(q[[0,3]],reference,rtol=0,atol=1e-10)
    if not smoke:
        with (OUT/f'{model}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,tags=tags,slots=slots,quality=q)


def report():
    daily, effects, support = [], [], []
    for model in MODELS:
        with np.load(OUT/f'{model}.npz') as z:
            days, blocks, tags, slots, q = [z[k] for k in ('days','blocks','tags','slots','quality')]
        counts = (q > [4,2]).sum(axis=(1,3,4))
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(group,(3000,len(group))) for block in np.unique(blocks)
                                 for group in [np.flatnonzero(blocks==block)]])
        if model == 'legacy':
            for day_idx,day in enumerate(days):
                tr = tags[:,day_idx]
                changed = slots[1,:,day_idx] != slots[0,:,day_idx]
                support.append((day,tr.sum(),tr.size,changed.sum(),changed.size))
        for arm,values in zip(ARMS,counts):
            daily.extend((model,arm,day,*v) for day,v in zip(days,15*values/25))
        base,target,remainder,full = counts
        contrasts = {'target_on_base':target-base, 'target_on_remainder':full-remainder,
                     'remainder_on_base':remainder-base, 'remainder_on_target':full-target,
                     'interaction':full-remainder-target+base, 'full_on_base':full-base}
        for name,delta in contrasts.items():
            minutes = 15*delta/25
            bounds = np.percentile(minutes[draws].mean(axis=1),[2.5,97.5],axis=0)
            for k,metric in enumerate(('nh4','max_do')):
                effects.append((model,name,metric,minutes[:,k].mean(),*bounds[:,k],
                                (delta[:,k]==0).sum()))
    output = pd.DataFrame(effects,columns='model contrast metric difference lo hi zero_days'.split())
    output.to_csv(OUT/'effects.csv',mode='x',index=False)
    pd.DataFrame(daily,columns='model arm day nh4 max_do'.split()).to_csv(OUT/'daily.csv',mode='x',index=False)
    pd.DataFrame(support,columns='day target_blocks total_blocks changed_steps total_steps'.split()).to_csv(OUT/'support.csv',mode='x',index=False)
    print(output.to_string(index=False))


if __name__=='__main__':
    base=np.array([[0,1,2,3, 4,5,6,7, 9,10,8]])
    shield=np.array([[1,0,2,3, 5,4,6,7, 10,8,9]])
    used=np.array([[1,0,0,0, 0,0,0,0, 1,0,0]])
    schedules,target=orders(base,shield,used)
    np.testing.assert_array_equal(target,[[True,False,False]])
    np.testing.assert_array_equal(schedules[1],[[1,0,2,3,4,5,6,7,9,10,8]])
    np.testing.assert_array_equal(schedules[2],[[0,1,2,3,5,4,6,7,10,8,9]])
    if sys.argv[1]=='report': report()
    else: run(sys.argv[1],sys.argv[2:]==['smoke'])
