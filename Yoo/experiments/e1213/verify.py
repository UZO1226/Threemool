"""Independently reconstruct six input sets, check saved proposals and paired results."""
import numpy as np
import pandas as pd
import torch
from history_probe import ARMS,MASKS,OUT,SOURCE,TABLES,WORLDS,allowed_days,old,inputs


def independent_inputs(sim,real):
    # Express the magnitude ratio as a multiplier on the whole observed correction.
    s = np.broadcast_to(sim,(6,*sim.shape)).astype(float).copy()
    delta = real.astype(float)-sim
    l = abs(delta[...,0])
    h = np.hypot(delta[...,11],delta[...,12])
    eps = np.minimum(l,h)
    for ids,weight,which in [([0],l,4),([11,12],h,5)]:
        factor = np.divide(eps,weight,out=np.zeros_like(eps),where=weight!=0)
        for col in ids:
            s[which,...,col] += delta[...,col]*factor
            s[1 if which==4 else 2,...,col] = real[...,col]
            s[3,...,col] = real[...,col]
    np.testing.assert_allclose(abs(s[4,...,0]-s[0,...,0]),np.linalg.norm(s[5,...,11:]-s[0,...,11:],axis=-1),atol=1e-9)
    return s.astype(np.float32)


@torch.no_grad()
def main():
    old.base.DeviceConfig().select_device(-1)
    torch.set_num_threads(1)
    days = allowed_days()
    daily = np.empty((2,8,3,33,5))
    valid = pd.read_csv(TABLES/'validity.csv').set_index(['world','mask'])
    for w,world in enumerate(WORLDS):
        with np.load(SOURCE/f'{world}_observations.npz') as z:
            sim,real = z['sim'],z['real']
        x = independent_inputs(sim,real)
        np.testing.assert_allclose(x,inputs(sim,real),atol=1e-6,rtol=0)
        for j,mask in enumerate(MASKS):
            past = np.stack([x[j,...,0]-x[j,...,k] for k in (11,12)])
            np.testing.assert_allclose((past.min(0)<-1e-5).mean(),valid.loc[(world,mask)].iloc[0])
        for s in range(8):
            with np.load(OUT/f'{world}_{s}.npz') as z:
                q = z['commands']
                np.testing.assert_equal(z['days'],days)
                np.testing.assert_equal(z['masks'],MASKS)
                np.testing.assert_equal(z['arms'],ARMS)
            with np.load(SOURCE/f'{world}_{s}.npz') as z:
                np.testing.assert_allclose(q[:,[0,3]],z['commands'][:,:2],atol=.03,rtol=0)
            np.testing.assert_allclose(q[2,[2,5]],q[2,[0,0]],atol=.03,rtol=0)
            # Sample each checkpoint and every input combination through the distribution mean.
            for a,arm in enumerate(ARMS):
                agent = old.load('full' if arm=='prior' else arm,s)
                part = x[:,::13,::9]
                norm = agent._t(agent.obs_normalizer(part.reshape(-1,13)))
                mu = agent.prior_action(norm) if arm=='prior' else agent.dist(norm).mean
                flow = 4500*(1+mu.clamp(-1,1).cpu().numpy().astype(float))
                np.testing.assert_allclose(flow.ravel(),q[a,:,::13,::9].ravel(),atol=.03,rtol=0)
            for m,(i,j) in enumerate(((0,3),(1,3),(2,3),(4,0),(5,0))):
                daily[w,s,...,m] = abs(q[:,i]-q[:,j]).reshape(3,33,5,95).mean((2,3))
    means = daily.mean(3)
    for row in pd.read_csv(TABLES/'levels.csv').itertuples(index=False,name=None):
        np.testing.assert_allclose(row[2:],means[WORLDS.index(row[0]),:,ARMS.index(row[1])].mean(0))
    sd = pd.read_csv(TABLES/'seeds.csv')
    assert len(sd)==24 and not sd.duplicated(['arm','seed']).any()
    for row in sd.itertuples():
        b,l,h,x,y = means[:,row.seed,ARMS.index(row.arm)].T
        cs = all(b>0),all(2*l<=b),all(l<h)
        assert (row.positive,row.halved,row.better,row.primary,row.matched)==(*cs,all(cs),all(x>y))
    gap = daily[...,[1,3]]-daily[...,[2,4]]
    rng,srng = np.random.default_rng(1121),np.random.default_rng(198)
    offsets = (np.array(days,'datetime64[D]')-np.datetime64(days[0])).astype(int)
    span = offsets[-1]+1
    draws = [gap.mean((1,3))]
    for _ in range(399):
        starts = rng.integers(span,size=(span+3)//4)
        dates = [(i+j)%span for i in starts for j in range(4)][:span]
        idx = [k for i in dates for k in np.flatnonzero(offsets==i)]
        draws.append(np.take(np.take(gap,srng.integers(8,size=8),axis=1),idx,axis=3).mean((1,3)))
    for row in pd.read_csv(TABLES/'contrasts.csv').itertuples():
        idx = ['level_minus_history_mae','matched_move_difference'].index(row.contrast)
        d = np.stack(draws)[:,WORLDS.index(row.world),ARMS.index(row.arm),idx]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],[d[0],*np.quantile(d[1:],[.025,.975])],atol=1e-7,rtol=0)
    print("Independent masks and equal physical lengths verified on every row; six conditions sampled on every checkpoint. Archived endpoints, history-blind prior, all 24 decisions and 399 resamples verified.")


if __name__=='__main__':
    main()
