"""Reconstruct each day's exceedance by exhaustive distances on unique query vectors."""
from support import ROOT, OUT
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

with np.load(ROOT/'e1287/inputs.npz') as raw:
    air = raw['zone'][:,:95]
    observations = raw['state'][:,:95]
    days = raw['days']
    blocks = raw['blocks']
daily = pd.read_csv(OUT/'daily.csv').set_index(['model','context','arm','day'])
cuts = pd.read_csv(OUT/'thresholds.csv').set_index(['model','context','fold'])
effects = pd.read_csv(OUT/'contrasts.csv').set_index(['model','context','arm'])
foldmap = {day: i % 3 for i,day in enumerate(sorted(days))}

def features(flow, obs, context):
    vol = flow.sum(-1)
    pieces = [np.log1p(vol)] + [flow[...,i]/vol for i in range(1,5)]
    if context:
        pieces += [np.broadcast_to(obs[...,0],vol.shape),np.broadcast_to(np.max(obs[...,2:],axis=-1),vol.shape)]
    return np.stack(pieces,axis=-1)

def exhaustive(x, library, sigma):
    unique,inverse = np.unique(x.reshape(-1,x.shape[-1]),axis=0,return_inverse=True)
    nearest = cdist(unique / sigma,library / sigma).min(axis=1)
    return nearest[inverse].reshape(x.shape[:-1])

assert len(daily) == 720 and daily.index.is_unique
for model in ('legacy','mapped'):
    with np.load(ROOT/'e1289'/f'{model}.npz') as archive:
        fixed,rank = archive['flows'][1]
    for context in (True,False):
        factual = features(air,observations,context)
        for k in range(3):
            ref,cal,ev = [np.array([foldmap[d] == f for d in days]) for f in ((k+2)%3,(k+1)%3,k)]
            library = np.concatenate(factual[ref])
            sigma = np.maximum(library.std(0),([.01]*5+[.1]*2)[:library.shape[1]])
            cutoff = np.percentile(exhaustive(factual[cal],library,sigma),95)
            np.testing.assert_allclose(cutoff,cuts.loc[(model,context,k),'threshold'])
            for arm,cmd in [('logged',air[:,None]),('uniform',air[:,None]*.982),('fixed',fixed),('rank',rank)]:
                for i in np.flatnonzero(ev):
                    ds = exhaustive(features(cmd[i],observations[i],context),library,sigma)
                    row = daily.loc[(model,context,arm,days[i])]
                    np.testing.assert_allclose([row.exceed_pct,row.mean_distance],[(ds>cutoff).mean()*100,ds.mean()],atol=1e-10)
        for arm in ('fixed','rank'):
            delta = (daily.loc[(model,context,arm)].exceed_pct-daily.loc[(model,context,'uniform')].exceed_pct).loc[days].to_numpy()
            rng = np.random.default_rng(0)
            samples = [rng.choice(np.flatnonzero(blocks==b),(3000,sum(blocks==b))) for b in sorted(set(blocks))]
            intervals = np.percentile(delta[np.concatenate(samples,axis=1)].mean(1),[2.5,97.5])
            reported = effects.loc[(model,context,arm)]
            np.testing.assert_allclose([delta.mean(),*intervals],[reported.delta_pp,reported.lo,reported.hi],atol=1e-10)
            assert bool(reported.pass_gate) == bool(delta.mean()>=10 and intervals[0]>0)
print('Exhaustive search reproduced 12 cutoffs, all 720 daily rows and all 8 paired contrasts.')
