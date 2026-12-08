"""Independent state recursion, past residuals, summary and interval checks."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1351')
out=parser.parse_args().out
raw=np.load(root/'e1287/inputs.npz')
order=raw['days'].argsort()
days,s,q,e=[raw[k][order] for k in ('days','state','zone','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
assert daily.index.is_unique and len(daily)==243
for f in range(3):
    z=np.load(out/f'fold{f}.npz'); old=np.load(root/f'e1347/fold{f}.npz')
    archive=np.load(root/f'e1350/fold{f}.npz')
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    orig=np.arange(7,84,4); test=np.arange(18+9*f,27+9*f)
    u=np.tile(orig,9); d=test.repeat(20)
    np.testing.assert_equal(z['dates'],days[d]); np.testing.assert_equal(z['u'],u)
    bias=[]
    for j,day in enumerate(test):
        prior=np.array([day-2,day-1])
        np.testing.assert_equal(days[prior],archive['calibration'][j])
        assert min(days[prior])>max(old['train'])
        residual=[]
        for cal in prior:
            t=orig+1
            x=np.column_stack((s[cal,t],e[cal,t],q[cal,t]/1000,q[cal,orig]/1000))
            pred=(s[cal,t,4]+bank[1][4].predict(x)).clip(0,upper[4])
            residual.extend(s[cal,t+1,4]-pred)
        b=np.mean(residual)
        np.testing.assert_allclose(archive['offsets'][j,1,:,0], b,atol=1e-12)
        bias.extend([b]*20)
    np.testing.assert_allclose(bias,z['bias'],atol=1e-12)
    # Use the exact frozen offsets for tree threshold comparisons.
    bias=z['bias']
    p=z['paths']; all_clips=z['clipped']
    obs=np.stack([s[d,u+2+h] for h in range(8)],axis=1); truth=obs[...,2:].max(-1)
    for a,(name,idx) in enumerate([('L',4),('F',0)]):
        cmds=old['air'][idx]; raw_paths=old['paths'][idx]
        np.testing.assert_equal(p[a,0],raw_paths)
        for mode,tag in enumerate(('N','O','S','R')):
            st=s[d,u+1]; last=q[d,u]
            for h in range(8):
                x=np.column_stack((st,e[d,u+h+1],cmds[:,h]/1000,last/1000))
                st=(st+np.stack([m.predict(x) for m in bank[1]],1)).clip(0,upper)
                result=st.copy()
                apply=tag in ('O','R') or (tag=='S' and h==0)
                v=st[:,4]+(bias if apply else 0.)
                result[:,4]=v.clip(0,upper[4])
                np.testing.assert_equal(all_clips[a,mode,:,h],(v<0)|(v>upper[4]))
                np.testing.assert_equal(result,p[a,mode,:,h])
                if tag!='O':
                    st=result
                last=cmds[:,h]
            top=p[a,mode,...,2:].max(-1); nh=p[a,mode,...,0]
            for j,day in enumerate(test):
                sel=d==day
                values=[abs(top[sel]-truth[sel]).mean(),abs(p[a,mode,sel,:,4]-obs[sel,:,4]).mean(),
                        abs(nh[sel]-obs[sel,:,0]).mean(),((top[sel]>2)!=(truth[sel]>2)).sum()*.75,
                        (top[sel]>2).sum()*.75,(nh[sel]>4).sum()*.75,nh[sel,-1].mean(),
                        cmds[sel].sum()/80]
                if name=='F': values[:4]=[np.nan]*4
                np.testing.assert_allclose(daily.loc[f,days[day],name+tag],values,atol=1e-9,equal_nan=True)
        for m in (2,3): np.testing.assert_equal(p[a,1,:,0],p[a,m,:,0])
    for day in test:
        sel=d==day; k=s[day,u[sel]+1,None,:]; mx=k[...,2:].max(-1)
        values=[abs(mx-truth[sel]).mean(),abs(k[...,4]-obs[sel,:,4]).mean(),
                abs(k[...,0]-obs[sel,:,0]).mean(),((mx>2)!=(truth[sel]>2)).sum()*.75]+[np.nan]*4
        np.testing.assert_allclose(daily.loc[f,days[day],'K'],values,atol=1e-9,equal_nan=True)
table=pd.read_csv(out/'intervals.csv')
assert len(table)==36 and not table.duplicated(['metric','contrast']).any()
ids=np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    g=daily[row.metric].unstack('arm').sort_index()
    if row.contrast=='R-N_effect': v=g.FR-g.LR-g.FN+g.LN
    else:
        a,b=row.contrast.split('-'); v=g[a]-g[b]
    arr=v.values.reshape(3,9)
    boot=sum(arr[f,(ids[:,f]+j)%9].sum(1) for j in range(3) for f in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[arr.mean(),*np.quantile(boot,[.025,.975])],atol=1e-9)
print('Verified 27 calibration offsets, eight paths per window, clipping, observed outcomes, 243 daily cells and 36 intervals.')
