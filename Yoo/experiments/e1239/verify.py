"""Independently recover timestamps, member votes, binary scores and calendar intervals."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from timing import HERE, ROOT, OUT


def main():
    split=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    dates=split['train'][148:161]+split['train'][168:188]
    assert not set(dates)&set(split['val']+split['test'])
    records=pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    daily=pd.read_csv(HERE/'daily.csv').set_index(['world','metric','day'])
    summary=pd.read_csv(HERE/'scores.csv').set_index(['world','metric'])
    assert daily.index.is_unique and summary.index.is_unique and len(daily)==132 and len(summary)==4
    minutes=pd.read_csv(HERE.parent/'e1223/daily.csv').set_index(['world','metric','day'])
    offsets=(np.array(dates,dtype='datetime64[D]')-np.datetime64(dates[0])).astype(int)
    lookup=dict(zip(offsets,range(len(dates))))
    span=offsets[-1]+1
    draws=np.random.default_rng(1121).integers(span,size=(399,(span+3)//4))
    samples=[]
    for starts in draws:
        times=[(start+k)%span for start in starts for k in range(4)][:span]
        samples.append([lookup[t] for t in times if t in lookup])
    for world in ('v11','past148'):
        with np.load(ROOT/f'e1210/{world}_0.npz') as src:
            np.testing.assert_equal(src['days'],dates)
            runs=src['values'][list(src['arms']).index('record')]
        with np.load(OUT/f'{world}.npz') as saved:
            np.testing.assert_equal(saved['days'],dates)
            np.testing.assert_equal(saved['metrics'],['nh4','do'])
            truth,pred=saved['truth'],saved['p']
        for c,metric in enumerate(['nh4','do']):
            daily_data=[]
            for i,day in enumerate(dates):
                obs=records.loc[day]
                assert len(obs)==96 and (obs.index[1:]-obs.index[:-1]==pd.Timedelta(minutes=15)).all()
                y=(obs['nh4']>4 if c==0 else (obs[['do1','do2','do3']]>2).any(axis=1)).to_numpy()[1:]
                votes=sum((runs[i*5+j,:,c+1]>(4 if c==0 else 2)).astype(int) for j in range(5))
                p=votes/5
                np.testing.assert_equal(pred[i,:,c],p)
                np.testing.assert_equal(truth[i,:,c],y)
                baseline=np.repeat(np.sum(votes)/(95*5),95)
                a=brier_score_loss(y,p,pos_label=True)
                b=brier_score_loss(y,baseline,pos_label=True)
                delta=a-b if abs(a-b)>1e-14 else 0.
                row=[y.mean(),p.mean(),a,b,delta,np.var(p),np.cov(p,y,ddof=0)[0,1]]
                np.testing.assert_allclose(daily.loc[(world,metric,day)],row,atol=1e-13,rtol=0)
                np.testing.assert_allclose(minutes.loc[(world,metric,day),['actual','model']].to_numpy(float),
                                           [sum(y)*15,sum(p)*15],atol=1e-8)
                daily_data.append(row)
            vals=np.array(daily_data)
            ds=vals[:,4]
            lo,hi=np.percentile([ds[index].mean() for index in samples],[2.5,97.5])
            expected=[*vals[:,[0,2,3,4]].mean(0),lo,hi,(ds<0).sum(),(ds==0).sum(),(ds>0).sum()]
            row=summary.loc[world,metric]
            np.testing.assert_allclose(row.iloc[:-1].astype(float),expected,atol=1e-12,rtol=0)
            assert row.passed==(hi<0)
    print('Verified all 33 observation timelines, 12540 forecast-label pairs, 132 daily scores, four calendar intervals and e1223 daily totals.')


if __name__=='__main__':
    main()
