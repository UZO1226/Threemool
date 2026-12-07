"""Replay two conditional order transfers from the archived shielded controller."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from darrow_env import Dynamics

ROOT=Path('/home/jio/fcsrl_src/results')
OUT=Path(os.environ.get('E1299_OUT',ROOT/'e1299'))
MODELS={'legacy':'e30/prepared/surrogate.pkl','mapped':'e35/zone_fix/corrected_surrogate.pkl'}
ARMS=('base','active','inactive','both')


def orders(base,shield,used):
    slots=np.repeat(base[None],4,axis=0)
    tags=[]
    for t in range(0,base.shape[-1],4):
        sl=slice(t,t+4)
        b,s=base[...,sl],shield[...,sl]
        pos=np.arange(t,t+b.shape[-1])
        eligible=((b==pos)==(s==pos)).all(-1) & (b!=s).any(-1)
        active=used[...,sl].any(-1)
        tag=np.where(eligible,np.where(active,1,2),0)
        tags.append(tag)
        for a,transfer in enumerate((tag==1,tag==2,eligible),start=1):
            slots[a,...,sl]=np.where(transfer[...,None],s,b)
    return slots,np.stack(tags,axis=-1)


def run(model,smoke):
    n=1 if smoke else 45
    with np.load(ROOT/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k][:n] for k in ('days','blocks','state','exo','zone')]
    with np.load(ROOT/f'e1297/{model}.npz') as z:
        np.testing.assert_array_equal(z['days'][:n],days)
        base,shield=z['slots'][0,:2,:,:n]
        reference=z['quality'][0,0,:,:n]
    used=[]
    for seed in range(5):
        with np.load(ROOT/f'e155/main/log_train_v11_fcsrl_s{seed}_shield_1000.npz') as z:
            index={key:i for i,key in enumerate(zip(z['day'],z['member']))}
            assert len(index)==len(z['day'])
            mask=z['used'][[index[d,m] for d in days for m in range(5)]]
            assert np.isin(mask,[0,1]).all()
            used.append(mask.reshape(n,5,95))
    slots,tags=orders(base,shield,np.stack(used))
    np.testing.assert_array_equal(slots==np.arange(95),np.broadcast_to(base==np.arange(95),slots.shape))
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
    np.testing.assert_allclose(q[0],reference,rtol=0,atol=1e-10)
    if not smoke:
        with (OUT/f'{model}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,tags=tags,slots=slots,quality=q)


def report():
    rows,daily,support=[],[],[]
    for model in MODELS:
        with np.load(OUT/f'{model}.npz') as z:
            days,blocks,tags,slots,q=[z[k] for k in ('days','blocks','tags','slots','quality')]
        minutes=15*(q>[4,2]).sum(-2).mean(axis=(1,3))
        rng=np.random.default_rng(0)
        draw=np.column_stack([rng.choice(ix,(3000,len(ix))) for b in np.unique(blocks)
                              for ix in [np.where(blocks==b)[0]]])
        if model=='legacy':
            for k,tag in enumerate(('active','inactive'),1):
                for j,d in enumerate(days):
                    support.append((d,tag,int((tags[:,j]==k).sum()),tags[:,j].size,
                                    int((slots[k,:,j]!=slots[0,:,j]).sum()),slots[0,:,j].size))
        for a,name in enumerate(ARMS):
            daily += [(model,name,d,*v) for d,v in zip(days,minutes[a])]
        I,N=minutes[1]-minutes[0],minutes[2]-minutes[0]
        contrasts={'active_base':I,'inactive_base':N,'both_inactive':minutes[3]-minutes[2],
                   'both_active':minutes[3]-minutes[1],'interaction':minutes[3]-minutes[2]-I}
        for name,delta in contrasts.items():
            ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
            for j,metric in enumerate(('nh4','max_do')):
                rows.append((model,name,metric,delta[:,j].mean(),*ci[:,j]))
    tab=pd.DataFrame(rows,columns='model contrast metric difference lo hi'.split())
    tab.to_csv(OUT/'effects.csv',mode='x',index=False)
    pd.DataFrame(daily,columns='model arm day nh4 max_do'.split()).to_csv(OUT/'daily.csv',mode='x',index=False)
    pd.DataFrame(support,columns='day stratum eligible_blocks total_blocks changed_steps total_steps'.split()).to_csv(OUT/'support.csv',mode='x',index=False)
    print(tab.to_string(index=False))


if __name__=='__main__':
    b=np.array([[1,2,0,3,4,6,7,5]])
    s=np.array([[2,0,1,3,4,7,5,6]])
    u=np.array([[0,1,0,0,0,0,0,0]])
    check,tag=orders(b,s,u)
    np.testing.assert_array_equal(tag,[[1,2]])
    np.testing.assert_array_equal(check[1],[[2,0,1,3,4,6,7,5]])
    if sys.argv[1]=='report': report()
    else: run(sys.argv[1],sys.argv[2:]==['smoke'])
