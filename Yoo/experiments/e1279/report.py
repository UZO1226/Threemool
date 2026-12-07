"""Validate decisions on each branch and compute date-paired operational differences."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1279_OUT',root/'e1279'))


def check_actions(tr,limits,rule):
    count=0
    for path in tr:
        free=0
        stop=0
        for t in range(24,88):
            # The legacy alarm uses float32 observations; the locked selector uses archived precision.
            prev,now=path[t-2:t,1]
            old,cur=map(float,np.array([prev,now],dtype=np.float32))
            flow=path[t-1,0]
            h=max(1,np.ceil((limits[1]-flow)/limits[2]))
            alarm=cur+max(cur-old,0)*h>=4
            a=-1
            if t<=83 and alarm and cur<4 and t>=free:
                free=t+12
                if rule is None:
                    a=1
                else:
                    value=flow if rule.feature=='air' else now-prev
                    a=int(rule.left if value<=rule.threshold else rule.right)
                if a==1:
                    stop=t+4
                count+=1
            assert path[t,7]==a and path[t,6]==(alarm and t>=stop)
        assert (path[:24,7]==-1).all() and (path[88:,7]==-1).all()
    return count


def diff(a,b):
    delta=a-b
    delta[...,0]=100*(a[...,0]/b[...,0]-1)
    return delta


def main():
    with np.load(root/'e1260/locked.npz') as z:
        days,blocks=z['days'][68:],z['blocks'][68:]
    rules=pd.read_csv(here.parent/'e1278/rules.csv',float_precision='round_trip')
    rng=np.random.default_rng(0)
    groups=[np.flatnonzero(blocks==b) for b in np.unique(blocks)]
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    effects=[]
    records=[]
    decisions=[]
    gates={}
    for w in ('v11','past148'):
        values={}
        for arm in ('A','M','P','always_S','v11','past148'):
            if arm in ('A','M','P'):
                if arm=='P':
                    f=root/'e1275'/f'{w}_reachable.npz'
                else:
                    name={'A':'full5','M':'full5_M'}[arm]
                    f=root/'e1274'/f'{w}_{name}_track.npz'
                with np.load(f) as z:
                    np.testing.assert_array_equal(days,z['day'][45:])
                    tr=z['trace'][225:]
                    limits=z['limits']
            else:
                with np.load(out/f'{w}_{arm}.npz') as z:
                    np.testing.assert_array_equal(days,z['days'])
                    tr=z['trace']
                rule=None if arm=='always_S' else rules[(rules.source==arm)&(rules.policy=='combined')].iloc[0]
                n=check_actions(tr,limits,rule)
                pick=tr[:,:,7]
                assert n==np.sum(pick>=0)
                decisions.append(dict(world=w,policy=arm,P=int(np.sum(pick==0)),S=int(np.sum(pick==1)),
                                      days_with_selection=int((pick.reshape(45,-1)>=0).any(1).sum())))
            assert tr.shape[:2]==(225,95)
            value=np.stack([tr[:,:,0].sum(1)/4,(tr[:,:,1]>4).sum(1)*15,
                            (tr[:,:,2]>2).sum(1)*15],axis=1).reshape(45,5,3).mean(1)
            values[arm]=value
            for date,(air,nh,do) in zip(days,value):
                records.append(dict(world=w,arm=arm,date=date,air=air,nh=nh,do=do))
        for arm in ('v11','past148','always_S','P','M'):
            a=values[arm]
            for ref in ('A','M','P','always_S'):
                if arm==ref:
                    continue
                b=values[ref]
                point=diff(a.mean(0),b.mean(0))
                low,high=np.quantile(diff(a[draws].mean(1),b[draws].mean(1)),[.025,.975],axis=0)
                line=dict(world=w,policy=arm,reference=ref)
                for j,name in enumerate(['air_pct','nh_min','do_min']):
                    line.update({name:point[j],name+'_low':low[j],name+'_high':high[j]})
                effects.append(line)
        cross=values['past148' if w=='v11' else 'v11'].mean(0)
        a,s=values['A'].mean(0),values['always_S'].mean(0)
        gates[w]=dict(team=bool(cross[0]<=.99*a[0] and (cross[1:]<=a[1:]).all()),
                      selection=bool(cross[0]<s[0] and (cross[1:]<=s[1:]).all()))
    for name,rows in [('effects',effects),('daily',records),('decisions',decisions)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),mode='x',index=False)
    (out/'gates.json').open('x').write(json.dumps(gates,indent=2)+'\n')
    print(gates)


if __name__=='__main__':
    main()
