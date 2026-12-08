"""Independently minimize calibration loss and replay every saved transition."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1353')
out=parser.parse_args().out
z=np.load(root/'e1287/inputs.npz')
order=z['days'].argsort()
days,s,q,e=[z[k][order] for k in ('days','state','zone','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
assert daily.index.is_unique and len(daily)==216
for f in range(3):
    raw=np.load(out/f'fold{f}.npz')
    ref=np.load(root/f'e1347/fold{f}.npz')
    old=np.load(root/f'e1352/fold{f}.npz')
    m=joblib.load(root/f'e1352/model{f}.joblib')
    bank,cap=joblib.load(root/f'e1322/models{f}.joblib')
    test=np.arange(18+9*f,27+9*f)
    gains=[]
    for i,day in enumerate(test):
        xx=[]; yy=[]
        for d in [day-2,day-1]:
            assert old['train'][-1]<days[d]<days[day]
            t=np.arange(95)
            x=np.column_stack((s[d,t],e[d,t],q[d,t]/1000,q[d,np.maximum(0,t-1)]/1000))
            x[:,4]=0.
            xx.append(m.predict(x))
            yy.append(s[d,t+1,4]-s[d,t,4])
        np.testing.assert_equal(raw['cal_dates'][i],days[[day-2,day-1]])
        x=np.ravel(xx); y=np.array(yy)
        expected=[0.,1.]
        for target in (y,y[:,(np.arange(95)-47)%95]):
            v=target.ravel()
            nz=x!=0
            choices=np.unique(np.clip(np.r_[0,1,v[nz]/x[nz]],0.,1.))
            losses=np.abs(v-choices[:,None]*x).sum(1)
            k=choices[losses<=losses.min()+1e-13][0]
            expected.append(k)
        np.testing.assert_allclose(expected,raw['gains'][i],rtol=0,atol=1e-10)
        gains.append(expected)
    d=test.repeat(20); u=np.tile(np.arange(7,84,4),9)
    np.testing.assert_equal(raw['dates'],days[d]); np.testing.assert_equal(raw['u'],u)
    obs=np.stack([s[d,u+h+2] for h in range(8)],1)
    actual=obs[...,2:].max(-1)
    for a,idx in enumerate((4,0)):
        air=ref['air'][idx]
        for j,name in enumerate('HMGD'):
            g=raw['gains'][:,j].repeat(20)
            cur=s[d,u+1]
            for h in range(8):
                t=u+h+1
                prev=air[:,h-1] if h else q[d,u]
                x=np.column_stack((cur,e[d,t],air[:,h]/1000,prev/1000))
                delta=[b.predict(x) for b in bank[1][:4]]
                x[:,4]=0
                delta.append(m.predict(x)*g)
                res=cur+np.stack(delta,axis=1)
                np.testing.assert_equal(raw['clipped'][a,j,:,h],(res[:,4]>cap[4]).astype(int)-(res[:,4]<0).astype(int))
                cur=res.clip(0,cap)
                np.testing.assert_equal(cur,raw['paths'][a,j,:,h])
                if a==0:
                    x=np.column_stack((s[d,t],e[d,t],q[d,t]/1000,q[d,t-1]/1000))
                    x[:,4]=0
                    np.testing.assert_equal(raw['reset'][j,:,h],(s[d,t,4]+g*m.predict(x)).clip(0,cap[4]))
            p=raw['paths'][a,j]
            if j<2: np.testing.assert_equal(p,old['paths'][a,2-j])
            mx=p[...,2:].max(-1); nh=p[...,0]
            for day in test:
                sel=d==day
                flags=mx[sel]>2; truth=actual[sel]>2
                quality=[abs(raw['reset'][j,sel]-obs[sel,:,4]).mean(),abs(p[sel,:,4]-obs[sel,:,4]).mean(),
                         abs(mx[sel]-actual[sel]).mean(),abs(nh[sel]-obs[sel,:,0]).mean()]
                volume=air[sel].sum((1,2)).mean()/4
                outcomes=[volume,nh[sel,-1].mean(),(nh[sel]>4).sum(1).mean()*15,flags.sum(1).mean()*15]
                alarms=[(flags&truth).sum(),(flags&~truth).sum(),(~flags&truth).sum()]
                if a: quality,alarms=[np.nan]*4,[np.nan]*3
                np.testing.assert_allclose(daily.loc[f,days[day],'LF'[a]+name],quality+outcomes+alarms,atol=1e-9)
tab=pd.read_csv(out/'intervals.csv')
assert len(tab)==28 and not tab.duplicated(['metric','left','right']).any()
seeds=np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in tab.itertuples():
    v=daily[row.metric].unstack('arm')
    v=(v[row.left]-v[row.right]).values.reshape(3,9)
    draws=sum(v[i,(seeds[:,i]+j)%9].sum(1) for i in range(3) for j in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[v.mean(),*np.quantile(draws,[.025,.975])],atol=1e-9)
print('Verified 54 fitted gains, 540 windows, eight recurrent paths and four measured-state resets per window, clips, 216 daily rows and 28 intervals.')
