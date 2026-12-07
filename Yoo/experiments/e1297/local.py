"""Replay local time ranks of archived commands on identical hourly zone air."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from darrow_env import Dynamics

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1297_OUT', ROOT/'e1297'))
ARMS = ('none', 'shield', 'risk')
TIES = ('record', 'clock')
MODELS = {'legacy':'e30/prepared/surrogate.pkl','mapped':'e35/zone_fix/corrected_surrogate.pkl'}


def rank_slots(recorded, rates, tie):
    """Every 4-slot block uses its own set of recorded values, including the final 3."""
    slots = np.empty(rates.shape,dtype=np.int16)
    volumes = np.broadcast_to(recorded,rates.shape)
    for t in range(0,rates.shape[-1],4):
        block = slice(t,t+4)
        v,r = volumes[...,block],rates[...,block]
        source = np.argsort(v,kind='stable')
        order = np.lexsort((v,r)) if tie=='record' else np.argsort(r,kind='stable')
        slots[...,block] = t + np.take_along_axis(source,np.argsort(order),axis=-1)
    return slots


def prepare(smoke):
    with np.load(ROOT/'e1287/inputs.npz') as z:
        n = 1 if smoke else 45
        days,blocks,state,exo,zone = [z[k][:n] for k in ('days','blocks','state','exo','zone')]
    zone = zone[:,:95]
    slots = np.empty((2,3,5,n,5,95),dtype=np.int16)
    for a,arm in enumerate(ARMS):
        for seed in range(5):
            with np.load(ROOT/'e155/main'/f'log_train_v11_fcsrl_s{seed}_{arm}_1000.npz') as z:
                lookup = {key:i for i,key in enumerate(zip(z['day'],z['member']))}
                assert len(lookup)==len(z['member'])
                rates = z['air'][[lookup[d,m] for d in days for m in range(5)]].reshape(n,5,95)
            for i,tie in enumerate(TIES):
                slots[i,a,seed] = rank_slots(zone.sum(-1)[:,None,:],rates,tie)
    expected = np.broadcast_to(np.arange(95),slots.shape)
    np.testing.assert_array_equal(slots//4,expected//4)
    np.testing.assert_array_equal(np.sort(slots,axis=-1),expected)
    return days,blocks,state,exo,zone,slots


def run(which,smoke):
    days,blocks,state,exo,zone,slots = prepare(smoke)
    day,member = np.indices(slots.shape[:-1])[-2:].reshape(2,-1)
    flows = zone[day[:,None],slots.reshape(-1,95)]
    for t in range(0,95,4):
        np.testing.assert_allclose(flows[:,t:t+4].sum(1),zone[day,t:t+4].sum(1),rtol=1e-12)
    model = Dynamics(ROOT/MODELS[which])
    with np.load(ROOT/f'e1287/{which}.npz') as z:
        np.testing.assert_array_equal(days,z['days'][:len(days)])
        factual = z['factual'][:len(days)]
    d = np.repeat(np.arange(len(days)),5)
    m = np.tile(np.arange(5),len(days))
    ref = state[d,0].copy()
    s = state[day,0].copy()
    previous = zone[day,0]
    quality = np.empty((len(day),95,2))
    for t in range(95):
        ref_prediction = model.step(ref,exo[d,t],zone[d,t],zone[d,max(0,t-1)],m)
        ref = np.maximum(0,state[d,t+1]+(ref_prediction-factual[d,m,t]))
        np.testing.assert_allclose(ref,state[d,t+1],atol=1e-9,rtol=0)
        pred = model.step(s,exo[day,t],flows[:,t],previous,member)
        s = np.maximum(0,state[day,t+1]+(pred-factual[day,member,t]))
        previous = flows[:,t]
        quality[:,t,0],quality[:,t,1] = s[:,0],s[:,2:].max(-1)
    assert np.isfinite(quality).all()
    if not smoke:
        with (OUT/f'{which}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,slots=slots,quality=quality.reshape(*slots.shape,2))


def report():
    daily, effects = [], []
    with np.load(ROOT/'e1287/inputs.npz') as z:
        volume = z['zone'][:,:95].sum(-1)
        s = z['state'][:,1:]
        obs = np.stack([s[...,0],s[...,2:].max(-1)],axis=-1)
    actual = 15*(obs>[4,2]).sum(-2)
    for name in MODELS:
        with np.load(OUT/f'{name}.npz') as z:
            days, blocks, slots, q = [z[k] for k in ('days','blocks','slots','quality')]
        minutes = 15*(q>[4,2]).sum(-2).mean(axis=(2,4))
        rng = np.random.default_rng(0)
        draws = np.concatenate([rng.choice(g,(3000,len(g))) for b in np.unique(blocks)
                                for g in [np.flatnonzero(blocks==b)]],axis=1)
        for i,tie in enumerate(TIES):
            for a,arm in enumerate(ARMS):
                placed = volume[np.arange(len(days))[None,:,None,None],slots[i,a]]
                off = (abs(placed/volume[None,:,None,:]-1)>.10).mean(axis=(0,2,3))
                for k,day in enumerate(days):
                    daily.append((name,tie,arm,day,*minutes[i,a,k],*actual[k],off[k]))
                if a==0:
                    continue
                for comparator,base in [('none',minutes[i,0]),('recorded',actual)]:
                    diff = minutes[i,a] - base
                    ci = np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
                    for j,metric in enumerate(('nh4','max_do')):
                        effects.append((name,tie,arm,comparator,metric,minutes[i,a,:,j].mean(),
                                        base[:,j].mean(),diff[:,j].mean(),*ci[:,j]))
    pd.DataFrame(daily,columns='model tie arm day nh4 max_do observed_nh4 observed_max_do off10'.split()).to_csv(OUT/'daily.csv',index=False,mode='x')
    df = pd.DataFrame(effects,columns='model tie arm comparator metric level baseline difference lo hi'.split())
    df.to_csv(OUT/'effects.csv',index=False,mode='x')
    print(df[df.tie=='record'].to_string(index=False))


if __name__=='__main__':
    flat=np.array([[0,0,0,0,0]])
    raw=np.array([[4,1,3,2,9]])
    np.testing.assert_array_equal(rank_slots(raw,flat,'record'),[[0,1,2,3,4]])
    np.testing.assert_array_equal(rank_slots(raw,flat,'clock'),[[1,3,2,0,4]])
    if sys.argv[1]=='report':
        report()
    else:
        run(sys.argv[1],sys.argv[2:]==['smoke'])
