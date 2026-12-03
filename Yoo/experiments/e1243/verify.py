"""Check both orders against individual paths and reconstruct commands independently."""
import json
import numpy as np
import pandas as pd
import torch
from transfer import ARMS,HERE,OUT,PERIODS,SOURCE,old


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    train=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    dates=train[148:161]+train[168:188]
    _,records=old.load_development(None)
    envs={w:old.HistoryEnv({d:records[d] for d in dates},old.fast.Dynamics(p/'surrogate.pkl')) for w,p in old.WORLDS.items()}
    levels=pd.read_csv(OUT/'periods.csv').set_index(['seed','world','arm','period'])
    gaps=pd.read_csv(OUT/'gaps.csv').set_index(['seed','world','arm'])
    assert levels.index.is_unique and len(levels)==64 and gaps.index.is_unique and len(gaps)==32
    for seed in range(8):
        agent=old.load('full',seed)
        with np.load(SOURCE/f'update_{seed}.npz') as z:
            steps=z['steps'][:3]
        for w,env in envs.items():
            for period,folder in PERIODS.items():
                with np.load(folder/f'{w}_{seed}.npz') as z:
                    paths=z['values'][:3]
                with np.load(OUT/f'{w}_{period}_{seed}.npz') as z:
                    cells=z['commands']
                    expected=dates[:16] if period=='early' else dates[16:]
                    episodes=[(d,m) for d in expected for m in range(5)]
                    assert list(zip(z['day'],z['member']))==episodes and list(z['arms'])==list(ARMS)
                assert cells.shape==(2,2,2,len(episodes),95)
                for i,arm in enumerate(ARMS):
                    c=cells[i]
                    for j in (0,1):
                        np.testing.assert_allclose(c[j,j],paths[(i+1)*j,:,:,0],atol=.06,rtol=0)
                        np.testing.assert_array_equal(c[j,0,:,0],c[j,1,:,0])
                    diff=c[1,1]-c[0,0]
                    first=c[1,0]-c[0,0]
                    second=c[1,1]-c[0,1]
                    avg=(first+second)*.5
                    np.testing.assert_allclose(diff-avg,.5*(c[1,1]-c[1,0]+c[0,1]-c[0,0]),atol=1e-9)
                    expected_row=[diff,avg,diff-avg,first,second,diff-second,diff-first]
                    summary=np.array([arr.sum()/(4*len(episodes)) for arr in expected_row])
                    np.testing.assert_allclose(levels.loc[seed,w,arm,period],summary,atol=1e-8)
                # Replay both end episodes on each source path with the sklearn process.
                sample=paths[:,[0,-1]].reshape(6,95,3)
                obs=env.reset([episodes[0],episodes[-1]]*3)
                for t in range(95):
                    x=agent._t(agent.obs_normalizer(obs))
                    h=agent.pi[:-1](agent.policy_input(x)).numpy()
                    mean=agent.dist(x).mean.numpy().ravel()
                    commands=4500*(1+np.clip(mean+steps[:,:-1]@h.T+steps[:,-1,None],-1,1))
                    for i in range(2):
                        for j,path in enumerate((0,i+1)):
                            for k,policy in enumerate((0,i+1)):
                                np.testing.assert_allclose(commands[policy,2*path:2*path+2],cells[i,k,j,[0,-1],t],atol=.06,rtol=0)
                    obs,_,_,done,_=env.step(sample[:,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],sample[:,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),sample[:,t,2],atol=1e-8,rtol=0)
                assert done
            for arm in ARMS:
                difference=levels.loc[seed,w,arm,'late']-levels.loc[seed,w,arm,'early']
                row=gaps.loc[seed,w,arm]
                np.testing.assert_allclose(row.iloc[:7].astype(float),difference,atol=1e-8)
                assert row.passed==(difference.total>0 and difference.path>difference.policy)
        print('verified',seed,flush=True)
    print('Verified all 32 raw command files, 64 period rows, 32 paired gaps and 192 sklearn paths.')


if __name__=='__main__':
    main()
