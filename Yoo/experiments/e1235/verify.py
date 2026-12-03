"""Independently check integrated outcomes, earlier published anchors and sample replay."""
from itertools import product
import numpy as np
import pandas as pd
import torch
from portability import HERE,OUT,Policy,allowed_days,anchors,old

def check():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days=allowed_days()
    _,records=old.load_development(None)
    table=pd.read_csv(HERE/'comparison.csv').set_index(['world','group','period','engine'])
    diag=pd.read_csv(HERE/'diagnostics.csv').set_index(['world','group'])
    historical=pd.read_csv(HERE.parent/'e1231/levels.csv').set_index(['world','period','group','method'])
    assert len(table)==24 and table.index.is_unique and len(diag)==4 and diag.index.is_unique
    for world,group in product(old.WORLDS,['even','odd']):
        seeds=list(range(int(group=='odd'),8,2))
        reference=anchors(world,group,seeds,list(product(days,range(5))))
        with np.load(OUT/f'{world}_{group}.npz') as z:
            x=z['values']
            np.testing.assert_equal(z['days'],days)
            np.testing.assert_equal(z['seeds'],seeds)
            assert z['max_diff'].shape==(4,2,95)
            direct=z['max_diff'].max()
        np.testing.assert_allclose(diag.loc[world,group],[direct,*abs(reference-x).reshape(-1,3).max(0)],atol=1e-9)
        for engine,trace in [('torch',reference),('numpy',x)]:
            for period,sl in [('early',slice(0,80)),('late',slice(80,165)),('all',slice(None))]:
                a=trace[:,sl]
                rates=np.array([a[...,0].sum((1,2))*.25,15*(a[...,1]>4).sum((1,2)),15*(a[...,2]>2).sum((1,2))]).T/a.shape[1]
                e,m=rates[0],rates[1:].mean(0)
                row=table.loc[world,group,period,engine]
                np.testing.assert_allclose(row.iloc[:9].to_numpy(float),[*e,*m,100*(e[0]/m[0]-1),*(e-m)[1:]],atol=1e-8,rtol=1e-10)
                assert row.joint==((e[0]/m[0]<=.99) and (e[1:]<=m[1:]).all())
                if period!='all' and engine=='torch':
                    for key,value in [('full_ensemble',e),('full_members',m)]:
                        np.testing.assert_allclose(value,historical.loc[world,period,group,key].to_numpy(float),rtol=1e-10)
        pairs=[(days[0],0),(days[-1],4)]
        env=old.HistoryEnv({d:records[d] for d,_ in pairs},old.fast.Dynamics(old.WORLDS[world]/'surrogate.pkl'))
        agents=[Policy(old.load('full',seed)) for seed in seeds]
        obs=env.reset(pairs*5)
        for t in range(95):
            blocks=obs.reshape(5,2,13)
            ens=np.mean([a.action(blocks[0]) for a in agents],axis=0)
            act=np.vstack([ens,*[a.action(blocks[j+1]) for j,a in enumerate(agents)]])
            stored=x[:,:,:,0][:,[0,-1],t]
            np.testing.assert_allclose(4500*(1+act),stored,atol=1e-6,rtol=0)
            obs,_,_,done,info=env.step(stored.ravel()/4500-1)
            result=np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1)])
            np.testing.assert_allclose(result,x[:,[0,-1],t,:].reshape(-1,3),atol=1e-8,rtol=0)
        assert done
    print('Verified 24 integrated comparisons, four agreement diagnostics and archived e1231 split scores.')
    print('Recomputed NumPy ensemble/member actions and sklearn dynamics for 40 selected paths, 95 transitions per path.')

if __name__=='__main__':
    check()
