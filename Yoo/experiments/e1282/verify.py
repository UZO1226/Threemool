"""Recompute library paths, rankings and daily union-event votes by date and origin."""
import numpy as np
import pandas as pd
from pathlib import Path
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from darrow_env import load_days

prep = Path('/home/jio/fcsrl_src/results/e139/main/prefix108/prepared')
out = Path(os.environ.get('E1282_OUT','/home/jio/fcsrl_src/results/e1282'))

daily = pd.read_csv(out/'daily.csv').set_index(['date','arm','endpoint'])
_, records = load_days(prep/'data.pkl')
with np.load(out/'records.npz') as z:
    days,lib,starts = z['days'],z['library'],z['starts']
    bank = np.asarray([records[d]['zone'] for d in lib])
    spread = bank.reshape(-1,5).std(0)
    paths,indices,stored = z['paths'],[z['selected'],z['uniform']],z['schedules']
    assert len(lib)==len(set(lib))==84 and max(lib)<min(days)
    for d,date in enumerate(days):
        squared = np.zeros((2,2))
        for i,t in enumerate(starts):
            row = d*len(starts)+i
            hist = records[date]['zone'][t-4:t]
            dif = (bank[:,t-4:t]-hist)/spread
            distance = sum(np.linalg.norm(dif[:,:,j],axis=1)/2 for j in range(5))
            expected = np.lexsort((lib,distance))[:5]
            np.testing.assert_array_equal(indices[0][row],expected)
            np.testing.assert_array_equal(indices[1][row],[8,25,42,58,75])
            obs = records[date]['state'][t+1:t+13]
            np.testing.assert_array_equal(obs,z['target'][row])
            flags = np.column_stack((obs[:,0]>4,(obs[:,2:]>2).any(1)))
            for a in range(2):
                np.testing.assert_array_equal(stored[a,row],bank[indices[a][row],t:t+12])
                x = paths[a,row].reshape(25,12,5)
                prob = np.column_stack(((x[:,:,0]>4).sum(0)/25,((x[:,:,2:]>2).sum(2)>0).sum(0)/25))
                squared[a] += np.square(prob-flags).sum(0)
        for a,arm in enumerate(['A','C']):
            for j,end in enumerate(['NH4','DO']):
                np.testing.assert_allclose(squared[a,j]/72,daily.loc[date,arm,end].brier,atol=1e-12)
print('All 174 neighbor sets and both flow libraries, measured targets and 116 A/C daily scores verified.')
