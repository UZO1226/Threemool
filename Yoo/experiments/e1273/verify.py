"""Independently check calibration, every constrained command, and published date-level outcomes."""
import numpy as np
import pandas as pd
from report import root,out,controls,keys
from constrained import dates,experiment

records=experiment.load_development(None)[1]
train=dates()[0][:23]
a=np.array([records[d]['air'] for d in train])
rates=np.diff(a)
peaks=np.minimum(rates[:,:-1],-rates[:,1:])
valleys=np.minimum(-rates[:,:-1],rates[:,1:])
limits=[a.min(),a.max(),rates.max(),-rates.min(),peaks.max(),valleys.max()]
print('historical limits',limits)
daily=pd.read_csv(out/'daily.csv').set_index(['world','control','mode','day']).sort_index()
effects=pd.read_csv(out/'effects.csv')
assert len(daily)==2160 and len(effects)==54
for w in ['v11','past148']:
    for c in controls:
        with np.load(out/f'{w}_{c}.npz') as z:
            np.testing.assert_array_equal(z['cal_days'],train)
            np.testing.assert_allclose(z['limits'],limits,atol=1e-9,rtol=0)
            for k,mode in enumerate(z['modes']):
                tr=z['trace'][k]
                act,nh,do,cmd=tr.transpose(2,0,1)
                expected=cmd.copy()
                if k>0:
                    expected=np.maximum(limits[0],expected)
                if k==2:
                    hi=np.full_like(expected,limits[1])
                    lo=np.full_like(expected,limits[0])
                    hi[:,1:]=np.minimum(hi[:,1:],act[:,:-1]+limits[2])
                    lo[:,1:]=np.maximum(lo[:,1:],act[:,:-1]-limits[3])
                    prior_step=np.diff(act)[:,:-1]
                    hi[:,2:]=np.where(prior_step < -limits[5]-1e-9,np.minimum(hi[:,2:],act[:,1:-1]+limits[5]),hi[:,2:])
                    lo[:,2:]=np.where(prior_step > limits[4]+1e-9,np.maximum(lo[:,2:],act[:,1:-1]-limits[4]),lo[:,2:])
                    expected=np.clip(cmd,lo,hi)
                np.testing.assert_allclose(act,expected,atol=1e-8,rtol=0)
                block=daily.loc[w,c,mode].loc[z['days']]
                stats=[act.sum(1)/4,15*(nh>4).sum(1),15*(do>2).sum(1),100*(abs(act-cmd)>1e-8).mean(1)]
                np.testing.assert_allclose(block.values,np.stack(stats,-1).reshape(90,5,4).mean(1))
    for e in effects[effects.world==w].itertuples():
        x=daily.loc[w,e.control,e.mode][e.metric].mean()
        y=daily.loc[w,e.baseline,e.mode][e.metric].mean()
        val=100*(x-y)/y if e.metric=='air' else x-y
        np.testing.assert_allclose(val,e.delta,atol=1e-10)
    print(w,'all constrained commands, per-day metrics and contrasts match')

with np.load(root/'e1260/locked.npz') as z:
    ids=z['blocks'][23:]
weights=np.zeros((3000,90),int)
draw=np.random.default_rng(0)
for b in sorted(set(ids)):
    indices=np.flatnonzero(ids==b)
    sampled=draw.choice(indices,(3000,len(indices)))
    np.add.at(weights,(np.arange(3000)[:,None],sampled),1)
for e in effects.itertuples():
    a=weights@daily.loc[e.world,e.control,e.mode][e.metric].values
    b=weights@daily.loc[e.world,e.baseline,e.mode][e.metric].values
    d=(a/b-1)*100 if e.metric=='air' else (a-b)/90
    np.testing.assert_allclose(np.percentile(d,[2.5,97.5]),[e.low,e.high],atol=1e-9)
print('54 paired uncertainty intervals verified')
