"""Build exact daily cost differences on shared-prefix feedback trajectories."""
from pathlib import Path
import sys
import joblib
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1093'))
from five_inputs import T, ROOT, evaluation

OUT=ROOT/'e1107'
CONDITIONS=('held','dev_raw','dev_refit')


def simulate(env,feedback,floor,pairs,plans):
    # plans: parallel schedules, episodes, decisions.
    k,n,_=plans.shape
    obs=env.reset(pairs*k)
    history=[obs[:,0].copy() for _ in range(4)]
    states=[]; trace=[]
    def features():
        full=np.column_stack([obs,obs[:,0]-history[-1],obs[:,0]-history[0]])
        return full.reshape(k,n,13)[-1].copy()
    for stage in range(7):
        states.append(features())
        action=plans[:,:,stage].ravel()
        for step in range(stage*12,95 if stage==6 else (stage+1)*12):
            factor=T.p.LEVELS[action,int(step%12>=6)] if step<84 else 1.
            history=[*history[1:],obs[:,0].copy()]
            obs,values=T.p.advance(env,feedback,factor,floor)
            trace.append(values[:,1].reshape(k,n))
    states.append(features())
    return np.stack(states,axis=1),np.stack(trace,axis=-1)


def save(name,**arrays):
    tmp=OUT/f'{name}.part.npz'
    np.savez_compressed(tmp,**arrays)
    tmp.replace(OUT/f'{name}.npz')


def main():
    OUT.mkdir(exist_ok=True)
    tr,_,env,floor=T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    f=joblib.load(ROOT/'e225/feedback.joblib')
    pairs=[(d,m) for d in tr[:81] for m in range(4)]
    rng=np.random.default_rng(1107)
    acts=rng.random((4,len(pairs),7)).argsort(axis=0)
    X=[];V=[]
    for script in acts:
        mask=np.arange(7)[None,:]<np.arange(8)[:,None]
        plans=np.where(mask[:,None,:],script[None,:,:],1)
        states,history=simulate(env,f,floor,pairs,plans)
        for j in range(1,8):
            end=(j-1)*12
            np.testing.assert_allclose(history[j,:,:end],history[j-1,:,:end],atol=1e-8,rtol=0)
        v=5*history.mean(-1).T
        np.testing.assert_allclose(np.diff(v,axis=1).sum(1),5*(history[-1]-history[0]).mean(1),atol=1e-6,rtol=0)
        with np.load(ROOT/'e241/raw_train_neutral.npz') as z:
            ix=np.flatnonzero(np.isin(z['day'],tr[:81]) & (z['member']<4))
            np.testing.assert_array_equal(z['day'][ix],[d for d,m in pairs])
            np.testing.assert_array_equal(z['member'][ix],[m for d,m in pairs])
            np.testing.assert_allclose(history[0],z['main'][ix,:,1],atol=1e-8,rtol=0)
        X.append(states);V.append(v)
    save('train',state=X,value=V,action=acts,day=[d for d,m in pairs],member=[m for d,m in pairs])
    for cond in CONDITIONS:
        world='refit' if cond=='dev_refit' else 'raw'
        _,_,env,floor=T.base.world(world)
        evaluation.reuse_identical_predictions(env)
        with np.load(ROOT/'e1103/A_0.npz') as z:
            days=z['day'][:27] if cond=='held' else z['day'][27:]
        assert not set(days)&set(tr[:81])
        pairs=[(d,m) for d in days for m in range(5)]
        plans=np.ones((8,len(pairs),7),int)
        for j in range(7):plans[j,:,j]=0
        x,h=simulate(env,f,floor,pairs,plans)
        diff=h[:-1]-h[-1:]
        local=np.stack([diff[j,:,12*j:12*(j+1)].mean(1) for j in range(7)],axis=1)
        daily=5*diff.mean(-1).T
        split='train' if cond=='held' else 'dev'
        with np.load(ROOT/f'e241/{world}_{split}_neutral.npz') as z:
            ix=np.flatnonzero(np.isin(z['day'],days))
            np.testing.assert_array_equal(z['day'][ix],np.repeat(days,5))
            np.testing.assert_array_equal(z['member'][ix],np.tile(np.arange(5),27))
            br=z['branches'][ix]
            np.testing.assert_allclose(x[:,:7],z['obs'][ix],atol=1e-7,rtol=0)
            np.testing.assert_allclose(local,(br[:,:,1,:,1]-br[:,:,0,:,1]).mean(-1),atol=1e-8,rtol=0)
            np.testing.assert_allclose(h[-1],z['main'][ix,:,1],atol=1e-8,rtol=0)
        save(cond,state=x[:,:7],local=local,daily=daily,day=days,member=np.arange(5),trace=h)
    print('Training prefix sums, neutral paths, evaluation states and three-hour responses verified.',flush=True)


if __name__=='__main__':
    main()
