"""Verify scores, time ordering, cutoffs, counts and paired AP intervals."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1354')
out=parser.parse_args().out
tab=pd.read_csv(out/'transitions.csv',float_precision='round_trip')
raw=np.load(root/'e1287/inputs.npz')
order=np.argsort(raw['days'])
days,s,e,q=[raw[k][order] for k in ('days','state','exo','zone')]
assert len(tab)==2268 and not tab.duplicated(['date','t']).any()
for fold in range(3):
    first=18+9*fold
    learner=joblib.load(root/f'e1352/model{fold}.joblib')
    cap=joblib.load(root/f'e1322/models{fold}.joblib')[1][4]
    split=np.load(root/f'e1352/fold{fold}.npz')
    series=[]
    for day in range(first-2,first+9):
        xx,yy=[],[]
        for t in range(8,92):
            common=np.r_[s[day,t,:4],0,e[day,t]]
            lag=q[day,t-1]/1000
            xx.append(np.r_[common,q[day,t]/1000,lag])
            yy.append(np.r_[common,lag,lag])
        cur=s[day,8:92,4]
        scores=np.stack([(cur+learner.predict(x)).clip(0,cap)-cur for x in (xx,yy)]
                        +[cur-s[day,7:91,4]],axis=1)
        if day>=first:
            b=tab[(tab.date==days[day])&(tab.fold==fold)]
            np.testing.assert_equal(b.t,np.arange(8,92))
            np.testing.assert_equal(b.change,s[day,9:93,4]-cur)
            np.testing.assert_equal(b[['M','A','P']].values,scores)
            assert split['train'][-1]<days[day-2]
            sorted_scores=np.sort(abs(np.vstack(series[-2:])),axis=0)
            position=.95*(len(sorted_scores)-1)
            left=int(position)
            thresholds=sorted_scores[left]+(position-left)*(sorted_scores[left+1]-sorted_scores[left])
            np.testing.assert_allclose(b[['threshold_M','threshold_A','threshold_P']].values,
                                       np.tile(thresholds,(84,1)),atol=1e-12)
        series.append(scores)
summary=pd.read_csv(out/'metrics.csv')
intervals=pd.read_csv(out/'intervals.csv')
assert len(summary)==6 and len(intervals)==3
ids=np.unique(tab.date,return_inverse=True)[1]
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
sample=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
weights=[np.bincount(row,minlength=27) for row in sample]
for group in ['all','onset']:
    sub=tab if group=='all' else tab[abs(tab.P)<=.1]
    truth=abs(sub.change.to_numpy())>.1
    ww=np.array(weights)[:,ids[sub.index]]
    ap={}
    for name in ['M','A','P']:
        scores=abs(sub[name].values)
        pred=scores>sub['threshold_'+name].values
        head=summary[(summary.subset==group)&(summary.method==name)].iloc[0]
        tp,fp,fn=(pred&truth).sum(),(pred&~truth).sum(),(~pred&truth).sum()
        observed=average_precision_score(truth,scores)
        empty=(ww[:,truth].sum(1)==0).sum()
        np.testing.assert_allclose([head.n,head.events,head.prevalence,head.AP,head.tp,head.fp,head.fn,
                                    head.precision,head.recall,head.empty_draws],
                                   [len(sub),truth.sum(),truth.mean(),observed,tp,fp,fn,tp/(tp+fp),tp/(tp+fn),empty])
        if group=='onset' and name=='A': continue
        ap[name]=np.r_[observed,[average_precision_score(truth,scores,sample_weight=w) if w[truth].sum() else 0. for w in ww]]
    for row in intervals[intervals.subset==group].itertuples():
        diff=ap[row.left]-ap[row.right]
        np.testing.assert_allclose([row.difference,row.lo,row.hi],[diff[0],*np.quantile(diff[1:],[.025,.975])],atol=1e-11)
print('Verified 2268 unique transitions, three scores and past-only cutoffs, both event subsets, six alarm rows and 3000 paired block draws for each contrast.')
