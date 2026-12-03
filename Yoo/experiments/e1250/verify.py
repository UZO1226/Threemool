"""Replay sample trajectories and recompute the three ensemble contrasts from raw files."""
import json
from itertools import product
import numpy as np
import pandas as pd
import torch
from ensemble_update import ARMS, HERE, OUT, SOURCE, old


def metrics(raw):
    return np.array([raw[...,0].mean()*23.75,(raw[...,1]>4).mean()*1425,(raw[...,2]>2).mean()*1425])


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    train=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    dates=train[148:161]+train[168:188]
    ep=list(product(dates,range(5)))
    _,records=old.load_development(None)
    ls=pd.read_csv(OUT/'levels.csv').set_index(['world','group','period','kind','arm'])
    sc=pd.read_csv(OUT/'scores.csv').set_index(['world','group','period','arm','ref'])
    assert len(ls)==48 and len(sc)==24
    for w,folder in old.WORLDS.items():
        env=old.HistoryEnv({d:records[d] for d in (dates[0],dates[-1])},old.fast.Dynamics(folder/'surrogate.pkl'))
        for group,start in [('even',0),('odd',1)]:
            seeds=list(range(start,8,2))
            agents=[old.load('full',s) for s in seeds]
            steps=[]
            for seed in seeds:
                with np.load(SOURCE/f'update_{seed}.npz') as z:
                    steps.append(z['steps'][:3])
            pts={}
            for i,arm in enumerate(ARMS):
                with np.load(OUT/f'{w}_{group}_{arm}.npz') as z:
                    assert list(z['seeds'])==seeds and list(zip(z['day'],z['member']))==ep
                    v,cmd=z['values'],z['proposals']
                assert v.shape==(165,95,3) and cmd.shape==(4,165,95)
                assert np.isfinite(v).all() and cmd.min()>=0 and cmd.max()<=9000
                np.testing.assert_allclose(v[...,0],cmd.sum(0)/4,rtol=0,atol=1e-8)
                if i==0:
                    with np.load(old.root/f'e1218/{w}_{group}_full.npz') as ref:
                        np.testing.assert_array_equal(v,ref['values'])
                obs=env.reset([ep[0],ep[-1]])
                for t in range(95):
                    for k,a in enumerate(agents):
                        x=a._t(a.obs_normalizer(obs))
                        h=a.pi[:-1](a.policy_input(x)).numpy()
                        step=steps[k][i]
                        mean=a.dist(x).mean.numpy().ravel()+h@step[:-1]+step[-1]
                        np.testing.assert_allclose(4500*(1+mean.clip(-1,1)),cmd[k,[0,-1],t],rtol=0,atol=.06)
                    obs,_,_,done,_=env.step(v[[0,-1],t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],v[[0,-1],t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),v[[0,-1],t,2],atol=1e-8,rtol=0)
                assert done
                for period,part,src in [('early',slice(80),SOURCE/'review_early'),('late',slice(80,None),SOURCE)]:
                    single=[]
                    for seed in seeds:
                        with np.load(src/f'{w}_{seed}.npz') as ref:
                            assert list(zip(ref['day'],ref['member']))==ep[part]
                            single.append(metrics(ref['values'][i]))
                    for kind,point in [('ensemble',metrics(v[part])),('solo',np.mean(single,axis=0))]:
                        np.testing.assert_allclose(ls.loc[(w,group,period,kind,arm)],point,atol=1e-8)
                        pts[period,kind,arm]=point
            for period,(arm,ref) in product(('early','late'),(('air','original'),('projected','original'),('projected','air'))):
                effects=[]
                for kind in ('ensemble','solo'):
                    a,b=pts[period,kind,arm],pts[period,kind,ref]
                    effects.append(np.r_[100*(b[0]-a[0])/b[0],(a-b)[1:]])
                e,s=effects
                row=sc.loc[(w,group,period,arm,ref)]
                np.testing.assert_allclose(row.iloc[:-1].astype(float),np.r_[e,s,e-s],atol=1e-8)
                assert row.passed==(e[0]>=1-1e-8 and max(e[1:])<=1e-8)
            print('verified',w,group,flush=True)
    print('Verified 1980 trajectories, 188100 mean commands, 24 sklearn replays and all 24 contrasts.')


if __name__=='__main__':
    main()
