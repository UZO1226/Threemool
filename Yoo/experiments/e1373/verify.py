"""Use explicit clock dummies and recompute the paired intervals independently."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=root/'e1373')
out = parser.parse_args().out
saved = np.load(out/'predictions.npz')
archive = np.load(root/'e1287/inputs.npz')
past = sorted(np.load(root/'e1260/locked.npz')['days'])
frame = pd.read_pickle(root/'e139/main/prefix148/prepared/data.pkl')['data']
scores = pd.read_csv(out/'comparison.csv').set_index(['target','method'])
frozen = np.load(root/'e1372/origins.npz')
np.testing.assert_equal(saved['pred'][:2], frozen['pred'][[2,3]])
slots = np.arange(4,92)
clock = np.eye(len(slots))
days = list(saved['dates'])
np.testing.assert_equal(days, past[68:])
for start in range(0,45,2):
    before = [d for d in past if d < days[start]][-68:]
    for j, (col, state_index) in enumerate([('do3',4), ('nh4',0)]):
        series = [frame.loc[d,col].to_numpy() for d in before]
        current = np.stack([s[slots] for s in series])
        lag = np.stack([s[slots-4] for s in series])
        delta = np.stack([s[slots+4] for s in series]) - current
        design = np.column_stack((np.tile(clock,(68,1)), current.ravel(), (current-lag).ravel()))
        beta = np.linalg.lstsq(design,delta.ravel(),rcond=None)[0]
        for d in range(start,min(start+2,45)):
            s = archive['state'][list(archive['days']).index(days[d]),:,state_index]
            np.testing.assert_equal(s[slots+4], saved['truth'][d,:,j])
            predicted = np.stack([s[slots]+delta.mean(0), 2*s[slots]-s[slots-4],
                s[slots]+np.c_[clock,s[slots],s[slots]-s[slots-4]]@beta])
            np.testing.assert_allclose(saved['pred'][2:,d,:,j], predicted.clip(0), atol=1e-10,rtol=0)
starts = np.random.default_rng(0).integers(0,45,(3000,15))
indices = np.array([[(k+l)%45 for k in row for l in (0,1,2)] for row in starts])
for j,target in enumerate(saved['targets']):
    errors = abs(saved['pred'][:,:,:,j]-saved['truth'][:,:,j])
    for i,method in enumerate(saved['methods']):
        d = (errors[0]-errors[i]).sum(axis=1)/88
        lo,hi = np.percentile(d[indices].mean(1),[2.5,97.5])
        np.testing.assert_allclose(scores.loc[target,method],
            [errors[i].mean(),d.mean(),lo,hi,(d<0).sum(),d[:22].mean(),d[22:].mean()],atol=1e-12)
print('Verified all 23 splits, 3960 paired origins, 5 predictions for both targets, and all 10 table rows.')
