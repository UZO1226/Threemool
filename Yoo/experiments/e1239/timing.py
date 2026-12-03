"""Does the within-day timing of predicted exceedances improve the Brier score?"""
import json
import os
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1239_OUT', ROOT/'e1239'))
LIMITS = np.array([4.,2.])
METRICS = ['nh4','do']
weights = runpy.run_path(str(HERE.parent/'e1121/report.py'))['weights']


def brier(p, y):
    return np.mean((p-y)**2,axis=1)


def main():
    split = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days = np.array([split['train'][i] for i in range(148,188) if i not in range(161,168)])
    assert len(days)==33 and not set(days)&set(split['val']+split['test'])
    data = pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    sensors = np.stack([data.loc[d,['nh4','do1','do2','do3']].to_numpy(dtype=float) for d in days])
    assert sensors.shape==(33,96,4) and np.isfinite(sensors).all()
    truth = np.stack([sensors[:,1:,0],sensors[:,1:,1:].max(2)],axis=2) > LIMITS
    dayscores, summary = [], []
    w = weights(days)
    OUT.mkdir(parents=True,exist_ok=True)
    for world in ('past148','v11'):
        with np.load(ROOT/f'e1210/{world}_0.npz') as z:
            assert z['arms'][6]=='record'
            np.testing.assert_array_equal(z['days'],days)
            levels = z['values'][6,:,:,1:3].reshape(33,5,95,2)
        assert np.isfinite(levels).all()
        p = (levels > LIMITS).mean(1)
        flat = p.mean(1,keepdims=True)
        timed_loss, flat_loss = brier(p,truth), brier(flat,truth)
        variance = p.var(1)
        covariance = ((p-flat)*(truth-truth.mean(1,keepdims=True))).mean(1)
        delta = timed_loss-flat_loss
        np.testing.assert_allclose(delta,variance-2*covariance,rtol=0,atol=1e-14)
        # Differences below machine precision can occur for constant forecasts.
        delta[np.abs(delta)<1e-14]=0
        np.savez_compressed(OUT/f'{world}.npz', days=days,metrics=METRICS,truth=truth,p=p)
        for k,metric in enumerate(METRICS):
            for i,day in enumerate(days):
                dayscores.append([world,metric,day,truth[i,:,k].mean(),p[i,:,k].mean(),timed_loss[i,k],
                                  flat_loss[i,k],delta[i,k],variance[i,k],covariance[i,k]])
            dist=w@delta[:,k]
            lo,hi=np.percentile(dist[1:],[2.5,97.5])
            summary.append([world,metric,truth[:,:,k].mean(),timed_loss[:,k].mean(), flat_loss[:,k].mean(),
                            dist[0],lo,hi,(delta[:,k]<0).sum(),(delta[:,k]==0).sum(),(delta[:,k]>0).sum(),hi<0])
    pd.DataFrame(dayscores,columns='world metric day observed predicted timed flat delta variance covariance'.split()).to_csv(HERE/'daily.csv',index=False)
    frame=pd.DataFrame(summary,columns='world metric observed timed flat delta lo hi better equal worse passed'.split())
    frame.to_csv(HERE/'scores.csv',index=False)
    print(frame.round(5).to_string(index=False))


if __name__=='__main__':
    y=np.array([[0,1]])
    assert brier(y,y).item()==0 and brier(np.array([[.5]]),y).item()==.25
    main()
