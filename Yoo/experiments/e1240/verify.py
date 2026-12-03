"""Recover every expert training label, refit both controls, and check closed-loop traces."""
import json
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from aggregate import HERE, OUT, old, Features


def direct_teacher(agents,obs):
    votes=[]
    for a in agents:
        normalized=a._t(a.obs_normalizer(obs))
        action=a.dist(normalized).mean.clamp(-1,1).cpu().numpy().ravel().astype(float)
        votes.append(4500*(1+action))
    return sum(votes)/len(votes)


def summarize(v):
    n=v.shape[0]
    return np.array([v[:,:,0].sum()/(4*n),15*(v[:,:,1]>4).sum()/n,15*(v[:,:,2]>2).sum()/n])


def replay(env,episodes,fit,features,agents,paths,states=None):
    obs=env.reset(episodes)
    for t in range(95):
        if states is not None:
            np.testing.assert_allclose(obs,states[:,t],rtol=0,atol=1e-5)
        x=features.get(obs,'learned')
        np.testing.assert_allclose(9000*np.clip(fit.predict(x),0,1),paths[:,t,0],rtol=0,atol=.15)
        np.testing.assert_allclose(direct_teacher(agents,obs),paths[:,t,3],rtol=0,atol=.08)
        obs,_,_,done,_=env.step(paths[:,t,0]/4500-1)
        np.testing.assert_allclose(env.state[:,0],paths[:,t,1],rtol=0,atol=1e-8)
        np.testing.assert_allclose(env.state[:,2:].max(1),paths[:,t,2],rtol=0,atol=1e-8)
    assert done


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    split=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    dates=split['train'][148:161]+split['train'][168:188]
    assert len(dates)==33 and not set(dates)&set(split['test']+split['val'])
    _,records=old.load_development(None)
    envs={w:old.HistoryEnv({d:records[d] for d in dates},old.fast.Dynamics(f/'surrogate.pkl')) for w,f in old.WORLDS.items()}
    table=pd.read_csv(HERE/'scores.csv').set_index(['world','group','ref'])
    levels=pd.read_csv(HERE/'levels.csv').set_index(['world','group','arm'])
    assert table.index.is_unique and len(table)==12 and levels.index.is_unique and len(levels)==16
    for offset,group in enumerate(['even','odd']):
        features=Features(offset)
        agents=[old.load('full',s) for s in range(offset,8,2)]
        with np.load(OUT/f'train_{group}.npz') as z:
            np.testing.assert_equal(z['seeds'],np.arange(offset,8,2))
            np.testing.assert_equal(z['days'],np.repeat(dates[:16],5))
            np.testing.assert_equal(z['members'],np.tile(range(5),16))
            x,s,y,path=[z[k] for k in ('teacher_states','student_states','teacher_air','student_paths')]
        parent=joblib.load(old.root/f'e1232/{group}.joblib')['learned']
        fits=joblib.load(OUT/f'{group}.joblib')
        replay(envs['v11'],[(dates[0],0),(dates[15],4)],parent,features,agents,path[[0,-1]],s[[0,-1]])
        for states,target in [(x,y),(s,path[:,:,3])]:
            batch=states.reshape(-1,13)
            preds=np.concatenate([direct_teacher(agents,b) for b in np.array_split(batch,19)])
            np.testing.assert_allclose(preds,target.ravel(),atol=.08,rtol=0)
        for arm,extra,targets in [('repeat',x,y),('aggregate',s,path[:,:,3])]:
            inputs=features.get(np.concatenate([x,extra]).reshape(-1,13),'learned')
            fit=make_pipeline(StandardScaler(),Ridge(alpha=1.))
            fit.fit(inputs,np.concatenate([y,targets]).ravel()/9000)
            np.testing.assert_allclose(fit.predict(inputs),fits[arm].predict(inputs),rtol=0,atol=1e-10)
        for w,env in envs.items():
            with np.load(OUT/f'{w}_{group}.npz') as z:
                np.testing.assert_equal(z['days'],np.repeat(dates[16:],5))
                np.testing.assert_equal(z['members'],np.tile(range(5),17))
                np.testing.assert_equal(z['arms'],['repeat','aggregate'])
                vals=z['values']
            assert vals.shape==(2,85,95,4)
            with np.load(old.root/f'e1232/{w}_{group}.npz') as z:
                metrics={'original':summarize(z['values'][2]),'teacher':summarize(z['teacher'])}
            for i,arm in enumerate(['repeat','aggregate']):
                v=vals[i]
                replay(env,[(dates[16],0),(dates[-1],4)],fits[arm],features,agents,v[[0,-1]])
                metrics[arm]=summarize(v)
                np.testing.assert_allclose(levels.loc[w,group,arm].own_teacher_mae,abs(v[:,:,0]-v[:,:,3]).mean())
            for name,m in metrics.items():
                np.testing.assert_allclose(levels.loc[w,group,name].iloc[:3],m)
            for name in ['repeat','teacher','original']:
                a,b=metrics['aggregate'],metrics[name]
                delta=a-b
                row=table.loc[w,group,name]
                np.testing.assert_allclose(row.iloc[:-1].astype(float),[100*delta[0]/b[0],*delta],atol=1e-8)
                assert row.passed==(a[0]<=.99*b[0] and a[1]<=b[1] and a[2]<=b[2])
    print('Verified 30400 expert training labels, 4 refits, 680 evaluation paths, 12 contrasts and 20 independent sklearn path replays.')


if __name__=='__main__':
    main()
