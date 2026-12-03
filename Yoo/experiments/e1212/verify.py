"""Validate observation timing, four policy inputs, and all primary comparisons."""
import numpy as np
import pandas as pd
import torch
from sensors import HERE,OUT,TABLES,ARMS,MASKS,WORLDS,old
import json


def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    split = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days = [split['train'][i] for i in range(148,188) if not 161<=i<168]
    _,record = old.load_development(None)
    measured = []
    for day in days:
        x = record[day]
        state = x['state'][:95].astype(np.float32)
        ex = x['exo'][:95]
        t = np.arange(95)
        prev = x['air'][np.maximum(t-1,0)].clip(0,9000)
        measured.append(np.column_stack([state,ex[:,0]/1000,ex[:,1]/10,ex[:,2:4],ex[:,4]/50,prev/9000,
                                         state[:,0]-state[np.maximum(t-1,0),0],state[:,0]-state[np.maximum(t-4,0),0]]).astype(np.float32))
    real = np.repeat(measured,5,axis=0)
    daily = np.empty((2,8,3,33,7))
    for w,world in enumerate(WORLDS):
        with np.load(OUT/f'{world}_observations.npz') as z:
            sim = z['sim']
            np.testing.assert_equal(z['days'],days)
            np.testing.assert_allclose(z['real'],real,atol=1e-7,rtol=0)
        np.testing.assert_array_equal(sim[:,:,5:11],real[:,:,5:11])
        env = old.HistoryEnv({days[0]:record[days[0]]},old.fast.Dynamics(old.WORLDS[world]/'surrogate.pkl'))
        obs = env.reset([(days[0],0)])
        for step in range(95):
            np.testing.assert_allclose(obs[0],sim[0,step],atol=1e-6,rtol=0)
            obs,*_ = env.step(env.historical_action())
        for s in range(8):
            with np.load(OUT/f'{world}_{s}.npz') as z:
                np.testing.assert_equal(z['arms'],ARMS)
                np.testing.assert_equal(z['masks'],MASKS)
                np.testing.assert_equal(z['days'],days)
                q = z['commands']
            assert q.shape == (3,4,165,95)
            if s==0:
                prior = q[2].copy()
            np.testing.assert_allclose(q[2],prior,atol=.02,rtol=0)
            if w==1:
                with np.load(OUT/f'v11_{s}.npz') as z:
                    np.testing.assert_allclose(q[:,3],z['commands'][:,3],atol=.02,rtol=0)
            # Evaluate original distribution at a spread of dates, members and times.
            for arm,a in enumerate(ARMS):
                agent = old.load('full' if a=='prior' else a,s)
                for mask in range(4):
                    take = [mask in (1,3),*[mask in (2,3)]*4,*[False]*6,*[mask in (1,3)]*2]
                    part = np.where(take,real[::11,::13],sim[::11,::13])
                    norm = agent._t(agent.obs_normalizer(part.reshape(-1,13)))
                    with torch.no_grad():
                        mu = agent.prior_action(norm) if a=='prior' else agent.dist(norm).mean
                    act = 4500*(1+mu.clamp(-1,1).cpu().numpy().astype(float))
                    np.testing.assert_allclose(act.ravel(),q[arm,mask,::11,::13].ravel(),atol=.03,rtol=0)
            b,n,o,r = q.reshape(3,4,33,5,95).transpose(1,0,2,3,4)
            be,ne,oe = [abs(x-r).mean((2,3)) for x in (b,n,o)]
            daily[w,s] = np.stack([be,ne,oe,(be-ne+oe)/2,(be-oe+ne)/2,(b-r).mean((2,3)),r.mean((2,3))],axis=-1)
    av = daily.mean(3)
    for row in pd.read_csv(TABLES/'seeds.csv').itertuples():
        b,n,o = av[:,row.seed,ARMS.index(row.arm),:3].T
        flags = (b>0).all(),(n<=b/2).all(),(n<o).all()
        assert (row.positive,row.halved,row.better,row.joint)==(*flags,all(flags))
    for row in pd.read_csv(TABLES/'levels.csv').itertuples(index=False,name=None):
        np.testing.assert_allclose(row[2:],av[WORLDS.index(row[0]),:,ARMS.index(row[1])].mean(0),atol=1e-7,rtol=0)
    rd,rs = np.random.default_rng(1121),np.random.default_rng(198)
    offs = (np.array(days,'datetime64[D]')-np.datetime64(days[0])).astype(int)
    span = offs[-1]+1
    gap = daily[...,1]-daily[...,2]
    draws = [gap.mean((1,3))]
    for _ in range(399):
        starts = rd.integers(span,size=(span+3)//4)
        ids = [(i+j)%span for i in starts for j in range(4)][:span]
        dates = [k for i in ids for k in np.flatnonzero(offs==i)]
        draws.append(np.take(np.take(gap,rs.integers(8,size=8),axis=1),dates,axis=3).mean((1,3)))
    for row in pd.read_csv(TABLES/'contrasts.csv').itertuples():
        d = np.array(draws)[:,WORLDS.index(row.world),ARMS.index(row.arm)]
        np.testing.assert_allclose([row.delta_mae,row.lo,row.hi],[d[0],*np.quantile(d[1:],[.025,.975])],atol=1e-7,rtol=0)
    print("Verified real observations and decision-time histories, sklearn first path per world, component swaps on all checkpoints, 24 seed rows, levels and 399 resamples from raw proposals.")


if __name__=="__main__":
    main()
