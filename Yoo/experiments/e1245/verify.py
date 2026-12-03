"""Check command-space geometry from the fit observations and independently replay endpoints."""
import itertools
import json
import numpy as np
import pandas as pd
import torch
from direction import HERE, NAMES, OUT, PERIODS, SOURCE, old


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    train=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    days=train[148:161]+train[168:188]
    _,records=old.load_development(None)
    envs={w:old.HistoryEnv({d:records[d] for d in days},old.fast.Dynamics(p/'surrogate.pkl')) for w,p in old.WORLDS.items()}
    levels=pd.read_csv(OUT/'levels.csv').set_index(['seed','world','period','arm'])
    scores=pd.read_csv(OUT/'scores.csv').set_index(['seed','world','period','arm','ref'])
    geom=pd.read_csv(OUT/'geometry.csv').set_index(['seed','arm'])
    assert len(levels)==len(scores)==128 and len(geom)==32
    for s in range(8):
        agent=old.load('full',s)
        with np.load(OUT/f'update_{s}.npz') as z,np.load(SOURCE/f'update_{s}.npz') as ref:
            steps=z['steps']
            np.testing.assert_equal(steps[:3],ref['steps'][:3])
            gradients=ref['half'].mean(0)
            predictions=z['predicted']
            np.testing.assert_allclose(predictions,steps@gradients.T)
        dot=np.zeros((4,4))
        nstate=0
        for k in range(4):
            with np.load(SOURCE/f'group_{k}/fit_{s}.npz') as z:
                obs=z['obs'].reshape(-1,13)
            for batch in np.array_split(obs,20):
                x=agent._t(agent.obs_normalizer(batch))
                h=agent.pi[:-1](agent.policy_input(x)).numpy()
                change=h@steps[:,:-1].T+steps[:,-1]
                dot+=change.T@change
                nstate+=len(x)
        dot/=nstate
        np.testing.assert_allclose(dot[2,2],dot[3,3],atol=1e-10)
        np.testing.assert_allclose(dot[1,2],dot[1,3],atol=1e-10)
        k=dot[1,2]/dot[1,1]
        np.testing.assert_allclose((steps[2]+steps[3])/2,k*steps[1],atol=1e-8)
        for i,arm in enumerate(NAMES):
            np.testing.assert_allclose(geom.loc[s,arm],[np.sqrt(dot[i,i]),*predictions[i]],atol=1e-8)
        for w,env in envs.items():
            for period,folder in PERIODS.items():
                ep=list(itertools.product(days[:16] if period=='early' else days[16:],range(5)))
                with np.load(OUT/f'{w}_{period}_{s}.npz') as z:
                    assert list(zip(z['day'],z['member']))==ep and tuple(z['arms'])==NAMES
                    v=z['values']
                assert v.shape==(4,len(ep),95,3) and np.isfinite(v).all()
                with np.load(folder/f'{w}_{s}.npz') as z:
                    np.testing.assert_equal(v[:3],z['values'][:3])
                if np.array_equal(steps[2],steps[3]):
                    np.testing.assert_equal(v[2],v[3])
                sample=v[:,[0,-1]].reshape(8,95,3)
                obs=env.reset([ep[0],ep[-1]]*4)
                params=np.repeat(steps,2,axis=0)
                for t in range(95):
                    x=agent._t(agent.obs_normalizer(obs))
                    base=agent.dist(x).mean.numpy().ravel()
                    h=agent.pi[:-1](agent.policy_input(x)).numpy()
                    command=4500*(1+(base+(h*params[:,:-1]).sum(1)+params[:,-1]).clip(-1,1))
                    np.testing.assert_allclose(sample[:,t,0],command,atol=.06,rtol=0)
                    obs,_,_,done,_=env.step(sample[:,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],sample[:,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),sample[:,t,2],atol=1e-8,rtol=0)
                assert done
                m=np.stack([v[...,0].mean((1,2))*23.75,(v[...,1]>4).sum(2).mean(1)*15,(v[...,2]>2).sum(2).mean(1)*15],axis=1)
                for i,arm in enumerate(NAMES):
                    np.testing.assert_allclose(levels.loc[s,w,period,arm],m[i],atol=1e-8)
                for i,j in ((2,3),(2,0),(3,0),(2,1)):
                    dd=m[i]-m[j]
                    row=scores.loc[s,w,period,NAMES[i],NAMES[j]]
                    pct=100*(m[i,0]/m[j,0]-1)
                    np.testing.assert_allclose(row.iloc[:4].astype(float),[pct,*dd],atol=1e-8)
                    assert tuple(row.iloc[4:])==(dd[1]<0,dd[1]<0 and dd[0]<=0 and dd[2]<=0,pct<=-1 and max(dd[1:])<=0)
        print('verified seed',s,flush=True)
    print('Verified 32 path files, 10560 episodes, 256 independent sklearn replays, 128 contrasts and fit-state geometry.')


if __name__=='__main__':
    main()
