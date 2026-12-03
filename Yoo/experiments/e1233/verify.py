"""Check raw parent anchors, aggregate contrasts and crossed actions in a reference plant."""
from itertools import product
import joblib
import numpy as np
import pandas as pd
import torch
from crossed import HERE,OUT,ARMS,CELLS,Features,allowed_days,old


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days=allowed_days()[16:]
    _,records=old.load_development(None)
    tab=pd.read_csv(HERE/'levels.csv').set_index(['world','group','arm','cell'])
    dec=pd.read_csv(HERE/'decomposition.csv').set_index(['world','group','arm'])
    assert len(tab)==48 and len(dec)==12 and tab.index.is_unique and dec.index.is_unique
    for w,g in product(old.WORLDS,['even','odd']):
        seed=int(g=='odd')
        with np.load(OUT/f'{w}_{g}.npz') as z, np.load(old.root/'e1232'/f'{w}_{g}.npz') as base:
            x=z['values']
            assert x.shape==(3,4,85,95,3) and np.isfinite(x).all()
            np.testing.assert_array_equal(z['cells'],CELLS)
            np.testing.assert_array_equal(z['arms'],ARMS)
            np.testing.assert_array_equal(z['days'],np.repeat(days,5))
            np.testing.assert_array_equal(z['members'],np.tile(range(5),17))
            for i in range(3):
                np.testing.assert_equal(x[i,0],base['teacher'])
            np.testing.assert_equal(x[:,3],base['values'])
            np.testing.assert_allclose(x[:,1,:,:,0],base['predictions'],atol=1e-8,rtol=0)
        teachers=[old.load('full',s) for s in range(seed,8,2)]
        feat=Features(seed)
        models=joblib.load(old.root/'e1232'/f'{g}.joblib')
        points=[(days[0],0),(days[-1],4)]
        env=old.HistoryEnv({d:records[d] for d,m in points},old.fast.Dynamics(old.WORLDS[w]/'surrogate.pkl'))
        # One reference plant for all twelve policy and schedule combinations.
        obs=env.reset(points*12)
        for t in range(95):
            for i,a in enumerate(ARMS):
                state=obs.reshape(3,4,2,13)[i]
                s_cmd=9000*np.clip(models[a].predict(feat.get(state[0],a)),0,1)
                t_cmd=sum(4500*(1+p.act_det(state[3])[:,0].astype(float)) for p in teachers)/4
                np.testing.assert_allclose(s_cmd,x[i,1,[0,-1],t,0],rtol=0,atol=.1)
                np.testing.assert_allclose(t_cmd,x[i,2,[0,-1],t,0],rtol=0,atol=.05)
            trace=x[:,:,[0,-1],t,:].reshape(-1,3)
            obs,_,_,done,info=env.step(trace[:,0]/4500-1)
            np.testing.assert_allclose(np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1)]),
                                       trace,rtol=0,atol=1e-8)
        assert done
        for i,a in enumerate(ARMS):
            for j,c in enumerate(CELLS):
                air,nh,do=x[i,j].transpose(2,0,1)
                actual=[air.sum()/340,15*np.count_nonzero(nh>4)/85,15*np.count_nonzero(do>2)/85]
                np.testing.assert_allclose(tab.loc[w,g,a,c],actual,rtol=1e-11)
            tt,st,ts,ss=x[i,...,0]
            rate=lambda u:u.sum()/340
            gap=rate(ss-tt)
            s,t=rate(ss-st),rate(ts-tt)
            state=(s+t)/2
            pol=rate(((ss-ts)+(st-tt))/2)
            vals=[gap,s,t,state,pol,abs(st-tt).mean(),abs(ss-ts).mean()]
            row=dec.loc[w,g,a]
            np.testing.assert_allclose(row.iloc[:-1].to_numpy(float),vals,rtol=1e-10,atol=1e-8)
            assert row.passes==(gap>0 and state>pol)
    print('Verified 48 cell levels, 12 paired decompositions, archived anchors and all eligibility flags.')
    print('Two matched examples per model and group, 95 steps each: reproduced crossed predictions and all four schedule outcomes with reference dynamics.')

if __name__=='__main__':
    check()
