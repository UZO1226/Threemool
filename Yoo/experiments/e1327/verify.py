"""Reconstruct the hybrid inputs day by day and verify the stored summaries."""
from pathlib import Path
from math import factorial
import os

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1327_OUT', root/'e1327'))
raw = np.load(root/'e1287/inputs.npz')
table = pd.read_csv(out/'daily.csv').set_index(['mode','date','direction'])
ci = pd.read_csv(out/'intervals.csv').set_index(['mode','comparison'])
blocks = np.random.default_rng(0).integers(0,9,(3000,3,3))
draws = np.concatenate([9*f + (blocks[:,f,j,None]+np.arange(3))%9
                        for f in range(3) for j in range(3)],axis=1)
for mode, slot, zone in [('local',1,4),('cyclic',2,2)]:
    contrasts = []
    for f in range(3):
        parent = np.load(root/f'e1326/fold{f}.npz')
        air = np.load(root/f'e1325/fold{f}.npz')['air']
        fit = joblib.load(root/f'e1326/models{f}.joblib')[mode][2]
        hi = joblib.load(root/f'e1322/models{f}.joblib')[1][4]
        saved = np.load(out/f'{mode}{f}.npz')
        np.testing.assert_array_equal(saved['dates'],parent['test'])
        for d, date in enumerate(parent['test']):
            row = np.flatnonzero(raw['days']==date).item()
            p = parent['paths'][slot,:2,d]
            v = np.empty((89,16))
            for m in range(16):
                state = p[0,:,2].copy()
                for g, idx in enumerate([slice(0,2),slice(2,4),slice(4,5)]):
                    if m & (1<<g):
                        state[:,idx] = p[1,:,2,idx]
                q = air[int(bool(m & 8)),d,:,:,zone]
                x = np.column_stack([state,raw['exo'][row,6:95],q[:,3]/1000,q[:,2]/1000])
                v[:,m] = np.clip(state[:,4]+fit.predict(x),0,hi)
            section = slice(d*89,(d+1)*89)
            np.testing.assert_array_equal(v,saved['values'][section])
            np.testing.assert_array_equal(v[:,0],p[0,:,3,4])
            np.testing.assert_array_equal(v[:,-1],p[1,:,3,4])
            assert (v[:,8:]<=v[:,:8]+1e-12).all()
            phi = np.zeros((89,4))
            for i in range(4):
                for m in range(16):
                    if m & (1<<i):
                        continue
                    k = m.bit_count()
                    phi[:,i] += (v[:,m+(1<<i)]-v[:,m])*factorial(k)*factorial(3-k)/24
            np.testing.assert_allclose(phi,saved['contributions'][section],atol=1e-12)
            change = v[:,-1]-v[:,0]
            carry = p[1,:,2,4]-p[0,:,2,4]
            np.testing.assert_array_equal(saved['carry'][section],carry)
            for label, subset in [('all',np.ones(89,bool)),('up',change>0),('down',change<0),('same',change==0)]:
                stats = np.column_stack([phi,carry,phi[:,2]-carry,change])[subset].sum(0)/89
                np.testing.assert_allclose(table.loc[mode,date,label],[f,subset.sum(),*stats],atol=1e-12)
            contrasts.append(((phi[:,2,None]-phi[:,:2])*(change>0)[:,None]).mean(0))
    for j, group in enumerate(['nitrogen','other_do']):
        diff = np.array(contrasts)[:,j]
        np.testing.assert_allclose(ci.loc[mode,group],[diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])],atol=1e-12)
    print(mode,'verified 27 days, 16 hybrids per origin, 4 input contributions, daily estimates and intervals')
