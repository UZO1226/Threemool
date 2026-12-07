"""Verify every reported daily Brier and pooled alarm count by target time."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(os.environ.get('E1281_OUT','/home/jio/fcsrl_src/results/e1281'))
daily = pd.read_csv(out/'daily.csv').set_index(['date','arm','endpoint'])
scores = pd.read_csv(out/'scores.csv').set_index(['arm','endpoint'])
with np.load(out/'forecasts.npz') as z:
    dates,origins,truth,paths = z['days'],z['starts'],z['truth'],z['paths']
    arms = list(z['arms'])
assert paths.shape==(4,29,6,5,12,5)
for k,name in enumerate(['NH4','DO']):
    def exceeds(v):
        return v[...,0]>4 if k==0 else np.max(v[...,2:5],axis=-1)>2
    pooled = {}
    for d,date in enumerate(dates):
        for a in [*arms,'H','T','Z']:
            total = np.zeros(4)
            for i,t in enumerate(origins):
                observed = exceeds(truth[d,t+1:t+13])
                if a in arms:
                    p = np.count_nonzero(exceeds(paths[arms.index(a),d,i]),axis=0)/5
                elif a=='H':
                    p = np.repeat(float(exceeds(truth[d,t])),12)
                elif a=='T':
                    slope = truth[d,t]-truth[d,t-1]
                    p = np.array([float(exceeds(truth[d,t]+lead*slope)) for lead in range(1,13)])
                else:
                    p = np.zeros(12)
                total += [sum((p-observed)**2),sum(observed),sum((p>=.5)&observed),sum(p>=.5)]
            np.testing.assert_allclose(total[0]/72,daily.loc[(date,a,name),'brier'],atol=1e-12)
            pooled[a] = pooled.get(a,np.zeros(4))+total
    for a,v in pooled.items():
        v[0] /= len(dates)*72
        np.testing.assert_allclose(v,scores.loc[(a,name),['brier','actual','hits','alarms']],atol=1e-12)
print('406 daily Brier scores, 14 pooled Brier scores and all event/alarm counts matched.')
