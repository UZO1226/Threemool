"""원 궤적과 독립 순위 및 선분 꼭짓점 계산으로 기간별 비교를 확인한다."""
import itertools
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from periods import ROOT, OUT, TABLES, FITS, PERIODS, HERE
sys.path.insert(0,str(HERE.parent/'e1153'))
from verify_excluded import best

def metrics(trace):
    air,nh,do=trace.transpose(3,0,1,2)
    return np.stack([air.sum(-1)/4,nh.mean(-1),15*(nh>4).sum(-1),15*(do>2).sum(-1)],axis=-1)

def verify():
    tab=pd.read_csv(TABLES/'periods.csv').set_index(['source','block'])
    assert len(tab)==8 and tab.index.is_unique
    early=pd.read_csv(HERE.parent/'e1154/review_blend.csv')
    for row in early.itertuples():
        a=tab.loc[(row.exp,row.block)]
        np.testing.assert_allclose(a[['R','r_lo','r_hi','C','c_lo','c_hi']].to_numpy(float),
                                   [row.gain,row.lo,row.hi,row.capacity,row.cap_lo,row.cap_hi],atol=1e-12)
    for block,period in enumerate(PERIODS,4):
        series=[]
        policies=[]
        for fit in FITS:
            with np.load(ROOT/f'e1139/{period}_{fit}.npz') as n,np.load(ROOT/f'e1151/{period}_{fit}.npz') as l,np.load(OUT/f'{period}_{fit}.npz') as z:
                days=z['day']
                np.testing.assert_array_equal(days,n['day'])
                np.testing.assert_array_equal(days,l['day'])
                assert z['digest']==n['digest']==l['digest']
                ids=[np.flatnonzero(n['arm']=='B').item()]
                ids.extend(np.flatnonzero((n['arm']=='N')&(n['setting']==q)).item() for q in l['q'])
                traces=n['trace'][ids]
                nh=z['nh']
                np.testing.assert_array_equal(nh[0],traces[0,:,:,1])
                np.testing.assert_allclose(z['target'],(nh[1:]-nh[0]).mean(-1).reshape(6,27,5),atol=1e-13,rtol=0)
                for j in range(6):
                    t=12*(j+1)
                    np.testing.assert_array_equal(nh[j+1,:,:t],nh[0,:,:t])
                    q,p=np.nonzero(~l['actions'][:,:,:j].any(-1))
                    np.testing.assert_allclose(l['scores'][q,p,j],z['score'][2,j].ravel()[p],atol=1e-13,rtol=0)
                policies.append(np.concatenate([metrics(traces),metrics(l['trace'])]).reshape(11,27,5,4).mean(2))
                series.append(np.concatenate([z['score'],z['target'][None]]).mean(-1))
        panel=np.mean(policies,axis=0)
        s=np.mean(series,axis=0)
        calendar=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
        length=calendar[-1]+1
        rng=np.random.default_rng(1121)
        bootstrap=[np.arange(27)]
        for _ in range(399):
            index=[(first+i)%length for first in rng.integers(length,size=(length+3)//4) for i in range(4)][:length]
            count=np.bincount(index,minlength=length)[calendar]
            bootstrap.append(np.repeat(np.arange(27),count))
        sums=np.stack([panel[:,b].mean(1) for b in bootstrap])
        delta=sums-sums[:,:1]
        delta[:,:,0]*=-100/sums[:,:1,0]
        c=best(delta[:,6:])-best(delta[:,1:6])
        gains=[]
        for b in bootstrap:
            r=np.mean([spearmanr(s[:,j,b].T,axis=0).statistic[:3,3] for j in range(6)],axis=0)
            gains.append([r[2]-r[0],r[2]-r[1]])
        a=tab.loc[('e1151',block)]
        for vals,cols in zip([*np.array(gains).T,c],[['R','r_lo','r_hi'],['R_pct','pct_lo','pct_hi'],['C','c_lo','c_hi']]):
            np.testing.assert_allclose(a[cols].to_numpy(float),[vals[0],*np.percentile(vals[1:],[2.5,97.5])],atol=1e-11)
    pairs=pd.read_csv(TABLES/'pairs.csv')
    assert len(pairs)==20 and not pairs.duplicated(['model','first','second']).any()
    for mode,source in [('original','e1152'),('early_excluded','e1153')]:
        for a,b in itertools.combinations(range(1,6),2):
            x=tab.loc[(source if a<4 else 'e1151',a)]
            y=tab.loc[(source if b<4 else 'e1151',b)]
            pair=pairs[(pairs.model==mode)&(pairs['first']==a)&(pairs.second==b)].iloc[0]
            assert np.sign((x.R-y.R)*(x.C-y.C))==pair.direction
    primary=pairs[pairs.model=='original'].direction
    v=json.loads((TABLES/'verdict.json').read_text())
    for name,value in [('concordant',1),('discordant',-1),('tied',0)]:
        assert v[name]==(primary==value).sum()
    print('16 source trajectory sets, neutral scores, matched dates, 8 period rows, 20 pair directions and verdict verified')

if __name__=='__main__':
    verify()
