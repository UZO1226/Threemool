"""Paired review contrasts on the previously evaluated 81 dates."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, zscore
from report import base, HERE, TIMES, EVAL, collect, interval

with np.load(base.ROOT/'e1147/predictions.npz') as z:
    days=z['day']
env,_,_=base.setup()
nh=np.array([env.day_data[d]['state'][list(TIMES),0] for d in days]).T
last,forest=collect(base.OLD,['last','forest'],days)
target=collect(EVAL,['target'],days)[0]
def combine(score, fn):
    return fn(score,axis=-1)+fn(nh,axis=-1)
x=np.stack([last,forest,nh,combine(last,zscore),combine(forest,zscore),
            combine(last,rankdata),combine(forest,rankdata),target])
def correlations(ids):
    ranks=rankdata(x[:,:,ids],axis=-1)
    ranks-=ranks.mean(-1,keepdims=True)
    ranks/=np.linalg.norm(ranks,axis=-1,keepdims=True)
    return (ranks[:-1]*ranks[-1]).sum(-1).mean(-1)
rows=[]
for name,indices in [('all',np.arange(81)),*[(f'fold{i+1}',idx) for i,idx in enumerate(np.array_split(np.arange(81),3))]]:
    n=len(indices)
    starts=np.random.default_rng(1121).integers(n,size=(399,(n+3)//4,1))
    draws=indices[((starts+np.arange(4))%n).reshape(399,-1)[:,:n]]
    values=np.array([correlations(ix) for ix in [indices,*draws]]).T
    for a,b,label in [(1,0,'forest-last'),(1,2,'forest-N'),(0,2,'last-N'),(4,3,'zforest-zlast'),(3,2,'zlast-N'),(6,5,'rankforest-ranklast'),(5,2,'ranklast-N')]:
        rows.append([name,label,*interval(values[a]-values[b])])
    if name=='all':
        print('draws >= .39',np.count_nonzero(values[1,1:]>=.39))
print('outside middle',correlations(np.r_[0:27,54:81])[:3])
pd.DataFrame(rows,columns=['period','contrast','point','lo','hi']).to_csv(HERE/'review_audit.csv',index=False)
