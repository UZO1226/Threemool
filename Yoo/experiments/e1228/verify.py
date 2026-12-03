"""Recompute gates from post-step records and diagnose the measurement range."""
import json
import numpy as np
import pandas as pd
from benchmark import ROOT, TABLES, OUT, TIMES, WORLDS


def verify():
    tab = pd.read_csv(TABLES/'summary.csv').set_index(['world','period'])
    daily = pd.read_csv(TABLES/'daily.csv').set_index(['world','day'])
    rows, decisions = [], []
    with np.load(OUT/'errors.npz') as files:
        days = files['days']
        np.testing.assert_array_equal(files['times'],TIMES)
        for world in ('measured',*WORLDS):
            if world == 'measured':
                with np.load(ROOT/'e1227/sensors.npz') as src:
                    previous,extrapolated,_,actual = src['estimates']
                # Rebuild the unclipped two-point line from the consecutive observations.
                with np.load(ROOT/'e1212/v11_observations.npz') as src:
                    hist = src['real'].reshape(33,5,95,13)[:,0:1,:,0].astype(float)
                truth,prior,older = (hist[:,:,TIMES-k] for k in (0,1,2))
                np.testing.assert_allclose(actual,truth[:,0],atol=1e-6)
            else:
                with np.load(ROOT/f'e1210/{world}_0.npz') as src:
                    np.testing.assert_array_equal(src['days'],days)
                    idx = src['arms'].tolist().index('record')
                    post = src['values'][idx,:,:,1].reshape(33,5,95)
                # Observation t precedes transition t, so it equals post-step state t-1.
                truth,prior,older = (post[:,:,TIMES-k] for k in (1,2,3))
            line = prior+(prior-older)
            cap = lambda x: np.clip(x,0.,10.)
            stored = files[world]
            for method,y in enumerate((prior,cap(line))):
                np.testing.assert_allclose(abs(y-truth),stored[...,method],rtol=0,atol=4e-6)
            projections = [('registered',truth,prior,cap(line)),('unclipped',truth,prior,line),
                           ('both_forecasts_clipped',truth,cap(prior),cap(line)),
                           ('sensor_range',cap(truth),cap(prior),cap(2*cap(prior)-cap(older)))]
            for mode,y,hold,trend in projections:
                err_hold = abs(hold-y)
                err_trend = abs(trend-y)
                for period,part in [('early',slice(16)),('late',slice(16,None))]:
                    daily_gain = (err_hold[part]-err_trend[part]).mean(axis=(1,2))
                    wins = int((daily_gain>0).sum())
                    if mode=='registered':
                        records = daily.loc[world].reindex(days[part])
                        np.testing.assert_allclose(daily_gain,records.gain,atol=3e-6,rtol=0)
                        saved = tab.loc[world,period]
                        assert wins==saved.wins
                        passed = daily_gain.mean()>0 and wins>len(daily_gain)/2
                        assert bool(saved.passed)==passed
                        if world!='measured':
                            decisions.append(passed)
                    rows.append([world,period,mode,(truth[part]>10).mean(),truth[part].max(),
                                 err_hold[part].mean(),err_trend[part].mean(),daily_gain.mean(),wins])
    decision = json.loads((TABLES/'gate.json').read_text())['run_closed_loop']
    assert len(decisions)==4 and all(decisions)==decision
    stats = pd.DataFrame(rows,columns='world period mode fraction_above10 max_nh4 held trend gain wins'.split())
    stats.to_csv(TABLES/'range_check.csv',index=False)
    print(stats.round(5).to_string(index=False))
    print('Verified recorded-air post-step alignment, per-time errors, 99 daily differences and gate.')


if __name__=='__main__':
    verify()
