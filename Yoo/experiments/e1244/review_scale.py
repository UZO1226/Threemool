"""Recover which schedule was reduced and separate conditional means from their weights."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/jio/fcsrl_src/results/e1244')


def main():
    parts=[]
    native=[]
    for w in ('v11','past148'):
        for p in ('early','late'):
            for s in range(8):
                with np.load(ROOT/f'{w}_{p}_{s}.npz') as z:
                    v=z['values']
                volume=v[...,0].sum(2)*.25
                nh=(v[...,1]>4).sum(2)*15
                do=(v[...,2]>2).sum(2)*15
                for j,k,ctrl in ((1,3,'bias'),(2,5,'air')):
                    side=np.where(abs(volume[0]-volume[j])<1e-6,'tie',np.where(volume[0]>volume[j],'projected',ctrl))
                    left=side=='projected'
                    factors=volume[[k,k+1]]/volume[[0,j]]
                    diff=nh[k]-nh[k+1]
                    delta=np.where(left,nh[k]-nh[0],nh[k+1]-nh[j])
                    parts.append(pd.DataFrame(dict(world=w,period=p,seed=s,ctrl=ctrl,side=side,
                        scale_diff=factors[0]-factors[1],cut=1-factors.min(0),nh=diff,penalty=delta)))
                    native.append([w,p,s,ctrl,(volume[0]-volume[j]).mean(),(nh[0]-nh[j]).mean(),(do[0]-do[j]).mean()])
    df=pd.concat(parts,ignore_index=True)
    by=['world','period','ctrl']
    groups=df.groupby(by+['side']).agg(n=('nh','size'),nh=('nh','mean'),cut=('cut','mean'),penalty=('penalty','mean'),increased=('penalty',lambda s:(s>0).sum()))
    groups.to_csv(HERE/'review_groups.csv')
    print(groups.query("ctrl=='bias' and period=='late'"))
    print('all correlations',df.groupby(by).apply(lambda t:t.nh.corr(t.scale_diff),include_groups=False).round(3).to_dict())
    k=df.query("side!='tie'").groupby(by).agg(cut=('cut','mean'),penalty=('penalty','mean'),increased=('penalty',lambda s:(s>0).sum()),n=('nh','size'))
    print(k)
    d=pd.DataFrame(native,columns=['world','period','seed','ctrl','air','nh','do'])
    print('native strict decreases, late',d.query("period=='late'").groupby(['world','ctrl'])[['air','nh','do']].agg(lambda s:(s < -1e-8).sum()))
    t=groups.xs(('late','bias'),level=('period','ctrl'))
    m=t.nh.unstack()
    weights=t.n.unstack().div(t.n.groupby('world').sum(),axis=0)
    mix=(weights.loc['v11']-weights.loc['past148'])@m.mean()
    within=(m.loc['v11']-m.loc['past148'])@weights.mean()
    print('v11 minus past148, mixture and conditional terms:',mix,within)
    print('native mean and joint outcomes',d.query("period=='late' and ctrl=='bias'").assign(joint=lambda x:(x.air<=0)&(x.nh<0)&(x.do<=0)).groupby('world').agg({'air':'mean','nh':'mean','do':'mean','joint':'sum'}))


if __name__=='__main__':
    main()
