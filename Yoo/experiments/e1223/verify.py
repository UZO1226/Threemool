"""Recount minutes directly and rebuild each calendar sample from selected days."""
import json
import numpy as np
import pandas as pd
from score import HERE, ROOT, TABLES


def main():
    days = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    daily = pd.read_csv(TABLES/'daily.csv').set_index(['world','day','metric'])
    scores = pd.read_csv(TABLES/'scores.csv').set_index(['world','metric','reference'])
    assert daily.index.is_unique and len(daily)==172 and len(scores)==12
    database = pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    with np.load(ROOT/'e1182/support.npz') as src:
        early_train,early_eval = np.split(src['days'],[84])
    for name in ('tree84','past148','v11'):
        if name=='tree84':
            train, dates = early_train,early_eval
            with np.load(ROOT/'e1184/replay.npz') as src:
                np.testing.assert_array_equal(train, src['train'])
                np.testing.assert_array_equal(dates, src['days'])
                roll = src['forecast'][0].transpose(1,0,2,3)
                predicted = (roll[...,0]>4, np.any(roll[...,2:]>2,axis=-1))
        else:
            train=[d for i,d in enumerate(days[:148]) if not any(start<=i<start+7 for start in [21,49,77,105,133])]
            dates=days[148:161]+days[168:188]
            with np.load(ROOT/f'e1210/{name}_0.npz') as src:
                roll=src['values'][list(src['arms']).index('record')].reshape(33,5,95,-1)
                predicted = (roll[...,1]>4,roll[...,2]>2)
        assert max(train)<min(dates)
        offsets=(np.array(dates,dtype='datetime64[D]')-np.datetime64(dates[0])).astype(int)
        span=int(offsets[-1]+1)
        starts=np.random.default_rng(1121).integers(span,size=(399,(span+3)//4))
        day_numbers=dict(zip(offsets,range(len(dates))))
        samples=[]
        for draw in starts:
            positions=[(start+j)%span for start in draw for j in range(4)][:span]
            samples.append([day_numbers[k] for k in positions if k in day_numbers])
        for metric, series in zip(['nh4','do'],predicted):
            events={}
            for day in [*train,*dates]:
                frame=database.loc[str(day)]
                events[day]=((frame.nh4>4) if metric=='nh4' else (frame[['do1','do2','do3']]>2).any(axis=1)).to_numpy()
            base=np.median([15*sum(events[d][1:]) for d in train])
            truth=np.array([15*sum(events[d][1:]) for d in dates])
            actual=15*series.sum(axis=2).mean(axis=1)
            morning=np.array([1425*int(events[d][0]) for d in dates])
            tab=daily.xs((name,metric),level=('world','metric')).loc[list(dates)]
            np.testing.assert_allclose(tab[['actual','model','median','morning']],np.column_stack((truth,actual,np.full(len(dates),base),morning)))
            for ref, pred in [('median',base),('morning',morning)]:
                err=abs(actual-truth)
                diff=err-abs(pred-truth)
                lo,hi=np.percentile([diff[idx].mean() for idx in samples],[2.5,97.5])
                row=scores.loc[name,metric,ref]
                np.testing.assert_allclose([err.mean(),abs(pred-truth).mean(),diff.mean(),lo,hi],
                    [row.model_mae,row.baseline_mae,row.difference,row.lo,row.hi],atol=1e-10)
                assert bool(hi<0)==row.passes
        print(name,len(train),'historical reference days;',len(dates),'evaluation days checked')
    print('Verified 172 daily records, 12 paired comparisons, 399 calendar draws each')


if __name__=='__main__':
    main()
