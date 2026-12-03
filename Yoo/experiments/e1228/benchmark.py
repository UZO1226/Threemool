"""Check whether simulated recorded-air paths preserve measured forecast ordering."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
TABLES = Path(os.getenv('E1228_TABLES', HERE))
OUT = Path(os.getenv('E1228_OUT', ROOT/'e1228'))
WORLDS = ('v11','past148')
TIMES = np.arange(4,93)


def compare(series):
    truth = series[...,TIMES]
    previous = series[...,TIMES-1]
    forecast = np.clip(2*previous-series[...,TIMES-2],0.,10.)
    return np.stack([np.abs(previous-truth),np.abs(forecast-truth)],axis=-1)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    split = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    excluded = set(split['val']+split['test'])
    for idx in (21,49,77,105,133,161):
        excluded.update(split['train'][idx:idx+7])
    days = [d for d in split['train'][148:188] if d not in excluded]
    assert len(days)==33
    with np.load(ROOT/'e1227/sensors.npz') as src:
        np.testing.assert_array_equal(src['days'],days)
        truth = src['estimates'][3]
        actual_errors = abs(src['estimates'][:2]-truth).transpose(1,2,0)[:,None,:,:]
    errors = {'measured':actual_errors}
    for world in WORLDS:
        with np.load(ROOT/f'e1212/{world}_observations.npz') as src:
            np.testing.assert_array_equal(src['days'],days)
            for key in ('real','sim'):
                series = src[key][:,:,0].reshape(33,5,95).astype(float)
                diff = compare(series)
                if key == 'real':
                    np.testing.assert_allclose(diff, np.broadcast_to(actual_errors,diff.shape),
                                               atol=3e-6,rtol=0)
                else:
                    errors[world] = diff
    np.savez_compressed(OUT/'errors.npz',days=days,times=TIMES,**errors)
    rows = []
    for name,values in errors.items():
        for day,(held,trend) in zip(days,values.mean(axis=(1,2))):
            rows.append([name,day,'early' if day in days[:16] else 'late',held,trend,held-trend])
    daily = pd.DataFrame(rows,columns='world day period held trend gain'.split())
    daily.to_csv(TABLES/'daily.csv',index=False)
    rows = []
    for (name,period),group in daily.groupby(['world','period']):
        ref = daily[(daily.world=='measured')&(daily.period==period)]
        assert group.day.tolist()==ref.day.tolist()
        wins = int(group.gain.gt(0).sum())
        agree = int((np.sign(group.gain.to_numpy())==np.sign(ref.gain.to_numpy())).sum())
        passed = group.gain.mean()>0 and wins>len(group)/2
        rows.append([name,period,group.held.mean(),group.trend.mean(),group.gain.mean(),
                     wins,agree,len(group),passed])
    tab = pd.DataFrame(rows,columns='world period held trend gain wins agreement days passed'.split())
    tab.to_csv(TABLES/'summary.csv',index=False)
    assert tab.loc[tab.world=='measured','passed'].all()
    passed = bool(tab.loc[tab.world!='measured','passed'].all())
    (TABLES/'gate.json').write_text(json.dumps({'run_closed_loop':passed},indent=2)+'\n')
    print(tab.round(5).to_string(index=False))
    print('run closed loop',passed)


if __name__=='__main__':
    np.testing.assert_array_equal(compare(np.arange(95,dtype=float)/10)[...,0],
                                  np.abs(np.arange(95)[TIMES-1]/10-np.arange(95)[TIMES]/10))
    np.testing.assert_allclose(compare(np.arange(95,dtype=float)/10)[...,1],0,atol=1e-12)
    main()
