"""농도 반복 규칙의 행동과 가능성 신호의 교정일 순위를 확인한다."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from feasibility import ROOT, HERE, QS, BITS, FITS, REF

def audit():
    with np.load(ROOT/'e1156/cal_3.npz') as ref:
        nh=ref['nh'];signals={'L':ref['source']}
        levels=ref['level']
    for arm in ('F','H'):
        with np.load(ROOT/f'e1157/cal_{arm}_3.npz') as data:
            signals[arm]=data['source']
    rows=[]
    pairs={name:(value,nh) for name,value in signals.items()}
    pairs.update({name+'_blend':((value+nh)/2,nh) for name,value in signals.items()})
    pairs['F_H']=(signals['F'],signals['H'])
    for name,(left,right) in pairs.items():
        r=[spearmanr(a.ravel(),b.ravel()).statistic for a,b in zip(left,right)]
        rows.append([name,*r,np.mean(r)])
    repeated=(nh+nh)/2
    np.testing.assert_array_equal(repeated,nh)
    cuts=np.percentile(repeated.reshape(6,-1),QS,axis=1)
    with np.load(ROOT/'e1121/cutoffs.npz') as z:
        np.testing.assert_array_equal(cuts,z['nh4'])
    for group in (3,4):
        for fit in FITS:
            with np.load(ROOT/f'e1156/run_{group}_{fit}.npz') as z:
                actions=np.zeros_like(z['n'])
                for j in range(6):
                    x=z['state'][j,actions,np.arange(135)]
                    s=REF.percentile(levels[j],x)
                    actions+=BITS[j]*((s+s)/2<=cuts[:,j,None])
                np.testing.assert_array_equal(actions,z['n'])
    pd.DataFrame(rows,columns=['signals',*map(str,range(1,7)),'mean']).to_csv(HERE/'review_overlap.csv',index=False)
    print('NH4 repeated: cutoffs and all 16 sets of actions equal to N')
if __name__=='__main__':
    audit()
