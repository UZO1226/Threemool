"""원 일정, 첫 결정 점수 및 표 전체를 별도 순위 구현으로 검산한다."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from neutral import FITS, ROOT, OUT, TABLES


def verify():
    table=pd.read_csv(TABLES/'ranks.csv',dtype={'window':str}).set_index(['block','rule','window'])
    assert len(table)==120 and table.index.is_unique
    agree=[]
    first=[]
    cache_count=np.zeros((2,6),int)
    for fold in range(3):
        parts=[]
        for fit in FITS:
            with np.load(OUT/f'{fit}_{fold}.npz') as z,np.load(ROOT/f'e1143/fit_{fit}.npz') as lib:
                days=z['day']
                lookup={d:i for i,d in enumerate(lib['day'])}
                rows=np.array([lookup[d] for d in days])
                np.testing.assert_array_equal(rows,np.arange(27)+27*fold)
                vals=lib['metrics'][:,:,1].reshape(64,81,5)
                ix=[np.flatnonzero((lib['schedules']==bit).all(axis=1)).item() for bit in np.eye(6)]
                expected=vals[ix][:,rows]-vals[0,rows]
                np.testing.assert_array_equal(z['target'],expected)
                parts.append(np.concatenate([z['score'],expected[None]]))
                codes=[]
                for arm,exp in enumerate(('e1152','e1153')):
                    with np.load(ROOT/f'{exp}/eval_{fit}_{fold}.npz') as original:
                        codes.append(original['codes'])
                        bits=lib['schedules'][codes[arm]]
                        for j in range(6):
                            neutral=~bits[:,:,:j].any(-1)
                            q,p=np.nonzero(neutral)
                            actual=z['score'][arm,j].ravel()[p]
                            np.testing.assert_array_equal(actual,original['signals'][q,p,j])
                            assert z['cached'][arm,j]==neutral.any(0).sum()
                cache_count+=z['cached']
                agree.append([(codes[0]==codes[1]).mean(),
                              (lib['schedules'][codes[0]]==lib['schedules'][codes[1]]).mean()])
        s=np.mean(parts,axis=(0,4))
        first.append(s[:,0])
        rng=np.random.default_rng(1121)
        draws=[np.arange(27)]+[np.array([(start+j)%27 for start in rng.integers(27,size=7) for j in range(4)][:27]) for _ in range(399)]
        # 열별 Spearman을 독립 계산해 표적 열과의 상관을 얻는다.
        rho=np.array([[spearmanr(s[:,j,idx].T,axis=0).statistic[:3,3] for j in range(6)] for idx in draws])
        arms={name:rho[:,:,i] for i,name in enumerate(('old','excluded','level'))}
        for name in ('old','level'):
            arms['excluded-'+name]=arms['excluded']-arms[name]
        for name,x in arms.items():
            vals={str(j+1):x[:,j] for j in range(6)}
            vals.update(mean6=x.mean(1),last5=x[:,1:].mean(1))
            for window,v in vals.items():
                np.testing.assert_allclose(table.loc[fold+1,name,window].values,[v[0],*np.percentile(v[1:],[2.5,97.5])],atol=1e-12,rtol=0)
    p=table.loc[2,'excluded','mean6']
    v=json.loads((TABLES/'verdict.json').read_text())
    assert v['direction']==('negative' if p.hi<0 else 'positive' if p.lo>0 else 'uncertain')
    np.testing.assert_allclose([v[k] for k in ('point','lo','hi')],p.to_numpy(),atol=1e-15)
    s=np.concatenate(first,axis=1)
    print('24 archives, six neutral prefixes, 120 table rows and verdict independently verified')
    print('same day schedule, same window decision',np.mean(agree,axis=0))
    print('first window ranks: old vs excluded, old vs target, excluded vs target',
          [spearmanr(s[a],s[b]).statistic for a,b in ((0,1),(0,3),(1,3))])
    print('cached forecast counts per window',cache_count.tolist(),'of',8*81*5)
if __name__=='__main__':
    verify()
