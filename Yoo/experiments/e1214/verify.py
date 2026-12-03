"""Check components, baseline alignment, independent dynamics, and report tables."""
import numpy as np
import pandas as pd
import torch
from anchored import OUT,TABLES,BASELINE,WORLDS,ARMS,allowed_days,old

NAMES = ['full_ref','frozen_ref','full_native','full_half','frozen_native','frozen_half','full_zero','record']


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    _,records = old.load_development(None)
    av = np.empty((2,8,8,33,3))
    for w,world in enumerate(WORLDS):
        for s in range(8):
            name = f'{world}_{s}.npz'
            with np.load(OUT/name) as z, np.load(BASELINE/name) as src:
                np.testing.assert_equal(z['arms'],ARMS)
                np.testing.assert_equal(z['days'],days)
                np.testing.assert_equal(src['days'],days)
                x = z['values']
                ref = src['values'][[src['arms'].tolist().index(a) for a in NAMES[2:]],...,:3]
            np.testing.assert_allclose(ref[-1,:,:,0],np.repeat([records[d]['air'][:95].clip(0,9000) for d in days],5,axis=0),atol=1e-7,rtol=0)
            np.testing.assert_allclose(x[:,:,0,0],ref[[0,2],:,0,0],atol=.05,rtol=0)
            np.testing.assert_allclose(x[...,0],4500*(1+(x[...,3]+(x[...,4]+x[...,5])/2).clip(-1,1)),atol=.002,rtol=0)
            assert x.shape==(2,165,95,6) and np.isfinite(x).all()
            v = np.concatenate([x[...,:3],ref]).reshape(8,33,5,95,3)
            a,n,d = v.transpose(4,0,1,2,3)
            av[w,s] = np.stack([a.sum((2,3))/20,(n>4).sum((2,3))*3,(d>2).sum((2,3))*3],axis=-1)
            if s==0:
                env = old.HistoryEnv({days[0]:records[days[0]]},old.fast.Dynamics(old.WORLDS[world]/'surrogate.pkl'))
                obs = env.reset([(days[0],0)]*2)
                agents = [old.load(a,0) for a in ARMS]
                nh0 = records[days[0]]['state'][0,0]
                for t in range(95):
                    for i,agent in enumerate(agents):
                        cur = obs[i:i+1]
                        hybrid = cur.copy()
                        hybrid[0,[0,11,12]] = [nh0,0,0]
                        def parts(row):
                            norm = agent._t(agent.obs_normalizer(row))
                            prior = agent.prior_action(norm)
                            return prior.item(),(agent.dist(norm).mean-prior).item()
                        p,r = parts(cur)
                        _,r0 = parts(hybrid)
                        np.testing.assert_allclose([p,r,r0],x[i,0,t,3:],atol=2e-5,rtol=0)
                    obs,*_ = env.step(x[:,0,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],x[:,0,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),x[:,0,t,2],atol=1e-8,rtol=0)
    means = av.mean(3)
    for row in pd.read_csv(TABLES/'levels.csv').itertuples(index=False,name=None):
        np.testing.assert_allclose(row[2:],means[WORLDS.index(row[0]),:,NAMES.index(row[1])].mean(0),atol=1e-7,rtol=0)
    sd = pd.read_csv(TABLES/'seeds.csv')
    assert len(sd)==72 and not sd.duplicated(['arm','ref','seed']).any()
    for row in sd.itertuples():
        a,b = [means[:,row.seed,NAMES.index(k)] for k in (row.arm,row.ref)]
        checks = all(a[:,0]<=.99*b[:,0]),all(a[:,1]<=b[:,1]),all(a[:,2]<=b[:,2])
        assert (row.saves,row.nh4,row.do,row.joint)==(*checks,all(checks))
    rs,rd = np.random.default_rng(198),np.random.default_rng(1121)
    offsets = (np.array(days,'datetime64[D]')-np.datetime64(days[0])).astype(int)
    span = offsets[-1]+1
    draws = [av.mean((1,3))]
    for _ in range(399):
        starts = rd.integers(span,size=(span+3)//4)
        sample = [(i+j)%span for i in starts for j in range(4)][:span]
        dates = [k for i in sample for k in np.flatnonzero(offsets==i)]
        draws.append(np.take(np.take(av,rs.integers(8,size=8),axis=1),dates,axis=3).mean((1,3)))
    for row in pd.read_csv(TABLES/'contrasts.csv').itertuples():
        mat = np.stack(draws)[:,WORLDS.index(row.world),:,['air_m3','nh4_min','do_min'].index(row.metric)]
        dif = mat[:,NAMES.index(row.arm)]-mat[:,NAMES.index(row.ref)]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],[dif[0],*np.quantile(dif[1:],[.025,.975])],atol=1e-7,rtol=0)
    print('Verified all 5280 new paths, archived controls, 72 seed comparisons, 399 paired resamples; independent policy components and sklearn dynamics on first episode, both worlds and arms.')


if __name__=='__main__':
    main()
