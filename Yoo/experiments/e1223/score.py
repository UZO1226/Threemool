"""Compare archived logged-air replays with two pre-specified daily forecasts."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
TABLES = Path(os.getenv('E1223_TABLES', HERE))
spec = importlib.util.spec_from_file_location('calendar', HERE.parent/'e1121/report.py')
calendar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calendar)
METRICS = ('nh4', 'do')


def quality(state):
    return np.stack([state[...,0],state[...,2:5].max(-1)],axis=-1)


def minutes(pair):
    return 15*(pair > [4.,2.]).sum(axis=-2)


def load():
    parts = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    train = parts['train']
    banned = {d for i,d in enumerate(train) if i//7 in (3,7,11,15,19,23)}
    banned.update(parts['val'] + parts['test'])
    frame = pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    def sensors(days):
        assert not set(days)&banned
        return np.stack([frame.loc[str(day),['nh4','no3','do1','do2','do3']].to_numpy(float) for day in days])
    with np.load(ROOT/'e1184/replay.npz') as z:
        early_fit, early_days = z['train'], z['days']
        actual = sensors(early_days)
        np.testing.assert_array_equal(actual,z['state'])
        early_prediction = minutes(quality(z['forecast'][0])).mean(0)
    later_fit = [d for d in train[:148] if d not in banned]
    later_days = np.array([d for d in train[148:188] if d not in banned])
    assert (len(early_fit),len(early_days),len(later_fit),len(later_days)) == (84,20,113,33)
    assert max(early_fit)<min(early_days) and max(later_fit)<min(later_days)
    yield 'tree84',early_days,sensors(early_fit),actual,early_prediction
    for name in ('past148','v11'):
        with np.load(ROOT/f'e1210/{name}_0.npz') as z:
            assert z['arms'][6]=='record'
            np.testing.assert_array_equal(z['days'],later_days)
            values = z['values'][6,:,:,1:3].reshape(len(later_days),5,95,2)
            pred = minutes(values).mean(1)
        yield name,later_days,sensors(later_fit),sensors(later_days),pred


def run():
    test=np.array([[[4.,2.],[5.,3.],[3.,3.]]])
    np.testing.assert_array_equal(minutes(test),[[15,30]])
    daily, comparisons = [], []
    for name, days, fit, actual, model in load():
        truth = minutes(quality(actual[:,1:]))
        median = np.median(minutes(quality(fit[:,1:])),axis=0)
        morning = (quality(actual[:,0]) > [4.,2.])*1425
        weights = calendar.weights(days)
        for j,metric in enumerate(METRICS):
            for i,day in enumerate(days):
                daily.append((name,day,metric,truth[i,j],model[i,j],median[j],morning[i,j]))
            model_error = abs(model[:,j]-truth[:,j])
            for label, baseline in [('median',median[j]),('morning',morning[:,j])]:
                base_error = abs(baseline - truth[:,j])
                scores = weights @ (model_error-base_error)
                lo,hi = np.quantile(scores[1:],[.025,.975])
                comparisons.append((name,metric,label,len(days),model_error.mean(),base_error.mean(),
                                    scores[0],lo,hi,hi<0))
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(daily,columns=['world','day','metric','actual','model','median','morning']).to_csv(TABLES/'daily.csv',index=False)
    result=pd.DataFrame(comparisons,columns=['world','metric','reference','days','model_mae','baseline_mae','difference','lo','hi','passes'])
    result.to_csv(TABLES/'scores.csv',index=False)
    print(result.to_string(index=False))
    print('four contrasts passing', result.groupby('world').passes.sum().to_dict())


if __name__=='__main__':
    run()
