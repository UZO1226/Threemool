"""Score the same dates with disjoint simulator members and model fits."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from allocation import ROOT, HERE, WORLDS, solve, score

DAYS=pd.read_csv(HERE/'context.csv').day.iloc[16:].tolist()
GROUP=np.arange(len(DAYS))
SPLITS=[([0,1,2],[3,4]),([3,4],[0,1,2]),([0,2,4],[1,3]),([1,3],[0,2,4])]


def load(seed):
    levels=[]
    for world in WORLDS:
        with np.load(ROOT/f'e1246/{world}_{seed}.npz') as z,np.load(ROOT/f'e1242/{world}_{seed}.npz') as ref:
            ep=list(itertools.product(DAYS,range(5)))
            assert list(zip(z['day'],z['member']))==list(zip(ref['day'],ref['member']))==ep
            v=np.concatenate((ref['values'][:1],z['values']))
        m=np.stack((v[...,0].sum(2)/4,(v[...,1]>4).sum(2)*15,(v[...,2]>2).sum(2)*15),axis=-1)
        levels.append(m.reshape(10,17,5,3).transpose(1,0,2,3))
    return np.stack(levels)


def normalized(data,members):
    levels=np.take(data,members,axis=3).mean(3)
    diff=levels-levels[:,:,:1]
    diff[...,0]*=100/levels[:,:,0,0].mean(1)[:,None,None]
    return diff


def run():
    rows=[]
    for seed in range(8):
        data=load(seed)
        full=normalized(data,range(5))
        cases=[('full','all',full,full)]
        for i,(train,test) in enumerate(SPLITS):
            cases.append(('members',str(i),normalized(data,train),normalized(data,test)))
        for i,w in enumerate(WORLDS):
            cases.append(('worlds',w,full[[i,i]],full[[1-i,1-i]]))
        for tag,split,train,test in cases:
            weights=solve(train,GROUP,len(GROUP))
            for sample,x in [('fit',train),('other',test)]:
                m=score(x,GROUP,weights)
                air=-m[:,0].max()
                nh,do=m[:,1:].max(0)
                rows.append([seed,tag,split,sample,air,nh,do,air>=1-1e-8 and max(nh,do)<=1e-8])
    s=pd.DataFrame(rows,columns='seed kind split sample saving nh do joint'.split())
    s.to_csv(HERE/'review_transfer.csv',index=False)
    print(s.groupby(['kind','sample'])[['saving','nh','do','joint']].mean())
    print(s[s['sample']=='other'].groupby(['kind','seed']).saving.mean().unstack().round(3))
    print(s.query("kind=='members' and sample=='other'").saving.ge(1).sum(),'member splits >=1%;',s.query("kind=='members' and sample=='other'").joint.sum(),'joint')


if __name__=='__main__':
    run()
