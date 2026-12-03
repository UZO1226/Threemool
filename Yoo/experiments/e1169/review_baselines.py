"""Audit the previous-day baseline, rare events and time-of-day residuals."""
from scipy.stats import spearmanr
import numpy as np
import pandas as pd
from report import ROOT, OUT, FITS, HERE, metrics, stats

def main():
    with np.load(ROOT/'e1122/train_0.npz') as z:
        tr=metrics(z['state'][:,1:])
        print("train NH days and mean",len(tr),sum(tr[:,0]>0),np.mean(tr[:,0]))
    for period in ('held','dev_raw'):
        with np.load(ROOT/f'e1122/{period}_0.npz') as z:
            days=z['day']; state=z['state']
        left=np.flatnonzero(np.diff(days.astype('datetime64[D]'))==np.timedelta64(1,'D'))
        truth=metrics(state[left+1,1:]); prev=metrics(state[left,1:])
        weight=stats.weights(days[left+1])
        paths=[]; predictions=[]
        for fit in FITS:
            with np.load(OUT/f'{period}_{fit}.npz') as z:
                np.testing.assert_array_equal(z['day'],days[left+1])
                np.testing.assert_array_equal(z['truth'],state[left+1])
                predictions.append([metrics(z[k]).mean(1) for k in ('carry','reset')])
                paths.append(z['reset'][:,:,:,0].mean(1))
        carry,reset=np.mean(predictions,axis=0)
        daily=pd.read_csv(HERE/'daily.csv')
        for j,k in enumerate(('nh_minutes','do_minutes','mean_nh')):
            frame=daily[(daily.period==period)&(daily.metric==k)].set_index('day').loc[days[left+1]]
            for key,values in [('carry',carry[:,j]),('reset',reset[:,j]),('observed',truth[:,j])]:
                np.testing.assert_allclose(frame[key],values)
            err=lambda x:abs(x-truth[:,j])
            print(period,k,"MAE zero/yesterday/train/carry/reset",
                  *[round(np.mean(err(x)),4) for x in (0,prev[:,j],tr[:,j].mean(),carry[:,j],reset[:,j])],
                  "prev-minus-reset",stats.summary(weight@(err(prev[:,j])-err(reset[:,j])))[:3],
                  "rank",*[round(spearmanr(truth[:,j],x[:,j]).statistic,4) for x in (carry,reset)])
        if period=='dev_raw':
            pred=np.mean(paths,axis=0); measured=state[left+1,1:,0]
            for ix in np.array_split(np.arange(95),4):
                print("quarter",ix[0],ix[-1],measured[:,ix].mean(),(pred[:,ix]-measured[:,ix]).mean())
            for i,d in enumerate(days[left+1]):
                if truth[i,0] or d in ('2021-09-05','2021-09-06'):
                    print(d,truth[i,[0,2]],carry[i,[0,2]],reset[i,[0,2]])
if __name__=='__main__':
    main()
