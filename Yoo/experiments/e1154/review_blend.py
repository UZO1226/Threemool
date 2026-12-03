"""저장된 중립 에피소드에 운전 당시의 백분위 교정표를 적용한다."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from neutral import FITS, ROOT

HERE=Path(__file__).resolve().parent

def percentiles(reference, data):
    return np.stack([(np.searchsorted(s,v,'left')+np.searchsorted(s,v,'right'))/(2*len(s))
                     for s,v in zip(reference,data)])

def series(fold,exp):
    day_arrays=[]
    with np.load(ROOT/exp/f'cal_{fold}.npz') as cal:
        for fit in FITS:
            with np.load(ROOT/f'e1154/{fit}_{fold}.npz') as z:
                days=z['day']
                np.testing.assert_array_equal(days,cal['held'])
                old,new,level=z['score']
                n=percentiles(cal['level'],level)
                h=percentiles(cal['history'],new if exp=='e1153' else old)
                day_arrays.append(np.stack([level,n,(n+h)/2,z['target']]).mean(-1))
    return days,np.mean(day_arrays,axis=0)

def audit():
    rows=[]
    for fold in range(3):
        for exp,arm in [('e1153','excluded-N'),('e1152','L-N')]:
            days,s=series(fold,exp)
            ix=np.arange(27)
            starts=np.random.default_rng(1121).integers(27,size=(399,7,1))
            draws=np.vstack([ix,((starts+np.arange(4))%27).reshape(399,-1)[:,:27]])
            r=rankdata(s[:,:,draws],axis=-1)
            r-=r.mean(-1,keepdims=True)
            r/=np.linalg.norm(r,axis=-1,keepdims=True)
            rho=(r[:-1]*r[-1]).sum(-1).mean(1)
            cap=pd.read_csv(HERE.parent/exp/'capacity.csv',dtype={'block':str})
            c=cap[(cap.block==str(fold+1))&(cap.arm==arm)].iloc[0]
            d=rho[2]-rho[0]
            rows.append([fold+1,exp,rho[0,0],rho[2,0],d[0],*np.quantile(d[1:],[.025,.975]),c.point,c.lo,c.hi,
                         s[3].std(-1).min(),s[3].std(-1).max(),(s[3]<0).mean()])
    pd.DataFrame(rows,columns=['block','exp','level','blend','gain','lo','hi','capacity','cap_lo','cap_hi',
         'min_sd','max_sd','negative_share']).to_csv(HERE/'review_blend.csv',index=False)
if __name__=='__main__':
    audit()
