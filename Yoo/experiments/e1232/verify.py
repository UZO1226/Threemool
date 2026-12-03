"""Check action alignment, fitted readouts, per-date metrics and reference dynamics."""
from itertools import product
import joblib
import numpy as np
import pandas as pd
import torch
from distill import HERE,OUT,ARMS,Features,allowed_days,old,teacher

def stats(v):
    p = v.reshape(17,5,95,3)
    return np.array([p[...,0].sum()/340,(p[...,1]>4).sum()*15/85,(p[...,2]>2).sum()*15/85])

def check():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    dates = allowed_days()
    _,data = old.load_development(None)
    fit_env = old.HistoryEnv({d:data[d] for d in dates[:16]},old.fast.FastDynamics(old.WORLDS['v11']/'surrogate.pkl'))
    table = pd.read_csv(HERE/'scores.csv').set_index(['world','group','arm'])
    gate = pd.read_csv(HERE/'gates.csv').set_index(['world','group'])
    assert len(table)==12 and len(gate)==4 and table.index.is_unique and gate.index.is_unique
    for seed,group in enumerate(('even','odd')):
        f = Features(seed)
        models = joblib.load(OUT/f'{group}.joblib')
        episodes = list(product(dates[:16],range(5)))
        train,lab,_ = teacher(fit_env,episodes,'v11',group)
        for arm in ARMS:
            x = f.get(train.reshape(-1,13),arm)
            sc,reg = models[arm].steps[0][1],models[arm].steps[1][1]
            np.testing.assert_allclose(sc.mean_,x.mean(0),rtol=0,atol=1e-9)
            xs = sc.transform(x)
            y = lab[:,:,0].ravel()/9000
            error = reg.predict(xs)-y
            np.testing.assert_allclose(xs.T @ error + reg.coef_,0.,rtol=0,atol=1e-6)
            assert abs(error.mean())<1e-9
        for world,path in old.WORLDS.items():
            with np.load(OUT/f'{world}_{group}.npz') as z, np.load(old.root/'e1218'/f'{world}_{group}_full.npz') as ref:
                pred,base,val = z['predictions'],z['teacher'],z['values']
                np.testing.assert_array_equal(z['arms'],ARMS)
                np.testing.assert_array_equal(z['days'],np.repeat(dates[16:],5))
                np.testing.assert_array_equal(z['members'],np.tile(range(5),17))
                np.testing.assert_equal(base,ref['values'][80:])
                np.testing.assert_equal(z['member_proposal'],ref['proposals'][0,80:])
                member_mae = abs(z['member_proposal']-base[:,:,0]).mean()
            assert val.shape==(3,85,95,3)
            reflevel = stats(base)
            maes = []
            for i,arm in enumerate(ARMS):
                mae = np.abs(pred[i]-base[:,:,0]).sum()/8075
                maes.append(mae)
                level = stats(val[i])
                diff = level-reflevel
                np.testing.assert_allclose(table.loc[world,group,arm].to_numpy(float),
                    [mae,member_mae,*reflevel,*level,100*diff[0]/reflevel[0],*diff[1:]],atol=1e-8,rtol=1e-11)
            np.testing.assert_equal(gate.loc[world,group].to_numpy(),
                [maes[2]<min(maes[:2]),np.all(diff<=0),level[0]<=.99*reflevel[0] and np.all(diff[1:]<=0)])
            # Compare a complete student path and a teacher path with the reference transition implementation.
            sample = [(dates[16],0),(dates[-1],4)]
            env = old.HistoryEnv({d:data[d] for d,m in sample},old.fast.Dynamics(path/'surrogate.pkl'))
            obs = env.reset(sample*4)
            for t in range(95):
                blocks = np.split(obs,4)
                replay = base[[0,-1],t,0]
                cmds = [replay]
                for i,arm in enumerate(ARMS):
                    model = models[arm]
                    predicted = 9000*np.clip(model.predict(f.get(blocks[0],arm)),0,1)
                    np.testing.assert_allclose(predicted,pred[i,[0,-1],t],rtol=0,atol=.1)
                    inferred = 9000*np.clip(model.predict(f.get(blocks[i+1],arm)),0,1)
                    np.testing.assert_allclose(inferred,val[i,[0,-1],t,0],rtol=0,atol=.1)
                    cmds.append(val[i,[0,-1],t,0])
                obs,_,_,done,_ = env.step(np.concatenate(cmds)/4500-1)
                target = np.concatenate([base[None,[0,-1],t,1:],val[:,[0,-1],t,1:]],axis=0)
                np.testing.assert_allclose(np.column_stack([env.state[:,0],env.state[:,2:].max(1)]),
                                           target.reshape(-1,2),rtol=0,atol=1e-8)
            assert done
    print('Verified six training normal equations, archived teacher commands, all twelve scores and four gates.')
    print('Checked 95 reference transitions for two trajectories per world, group and policy including teacher.')

if __name__=='__main__':
    check()
