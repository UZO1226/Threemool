"""Check every applied command, the next PI proposal, and contrasts against the daily records."""
import numpy as np
import pandas as pd
from factorial import dates,experiment
from report import out,root,controls,modes,read,resamples

daily=pd.read_csv(out/'daily.csv').set_index(['world','control','mode','day']).sort_index()
effects=pd.read_csv(out/'effects.csv')
factors=pd.read_csv(out/'factors.csv')
assert (len(daily),len(factors),len(effects))==(2700,42,36)
records=experiment.load_development(None)[1]
with np.load(root/'e1260/locked.npz') as z:
    draw,om=resamples(z['blocks'][23:])
for w in ['v11','past148']:
    for c in controls:
        with np.load(root/'e1273'/f'{w}_{c}.npz') as z:
            lim=z['limits']
        for m in modes:
            ds,tr=read(w,c,m)
            a,nh,do,cmd=tr[:,:,:4].transpose(2,0,1)
            block=daily.loc[w,c,m].loc[ds]
            vals=np.stack((a.sum(1)/4,15*(nh>4).sum(1),15*(do>2).sum(1)),-1)
            np.testing.assert_allclose(vals.reshape(90,5,3).mean(1),block.values)
            if m in ('floor','bounded'):
                continue
            ceil=9000 if m=='rate' else lim[1]
            hi=np.full_like(a,ceil)
            lo=np.full_like(a,lim[0])
            if m!='cap':
                hi[:,1:]=np.minimum(hi[:,1:],a[:,:-1]+lim[2])
                lo[:,1:]=np.maximum(lo[:,1:],a[:,:-1]-lim[3])
                rise=np.diff(a)[:,:-1]
                lo[:,2:]=np.where(rise>lim[4]+1e-9,np.maximum(lo[:,2:],a[:,1:-1]-lim[4]),lo[:,2:])
                hi[:,2:]=np.where(rise < -lim[5]-1e-9,np.minimum(hi[:,2:],a[:,1:-1]+lim[5]),hi[:,2:])
            np.testing.assert_allclose(a,np.clip(cmd,lo,hi),rtol=0,atol=1e-8)
            prop,internal=tr[:,:,4],tr[:,:,5]
            expected=np.clip(prop+(a-cmd),0,9000) if m=='track' else prop
            np.testing.assert_allclose(internal,expected,rtol=0,atol=1e-8)
            initial=np.repeat([records[d]['state'][0,0] for d in ds],5)
            initial_air=np.repeat([records[d]['air'][0] for d in ds],5)
            current=np.column_stack((initial,nh[:,:-1])).astype(np.float32).astype(float)
            target=np.full(95,3.2)
            if c=='full5_M':
                target[24:88]=3.35
            base=np.column_stack((initial_air,internal[:,:-1]))
            inc=4000*np.diff(current,prepend=current[:,:1])+1600*(current-target)
            np.testing.assert_allclose(prop,np.clip(base+inc,0,9000),rtol=0,atol=1e-8)
        f,cap,rate,b=[daily.loc[w,c,m].nh4.to_numpy() for m in modes[:4]]
        part=(cap-f+b-rate)/2
        other=b-f-part
        series=[cap-f,rate-f,b-f,part,other,cap-rate,b-cap-rate+f]
        for k,d in zip(['cap_only','rate_only','both','cap_part','rate_part','cap_minus_rate','interaction'],series):
            s=factors[(factors.world==w)&(factors.control==c)&(factors.term==k)].iloc[0]
            np.testing.assert_allclose([d.mean(),*np.percentile(d[draw].mean(1),[2.5,97.5]),d[om].mean(1).min(),d[om].mean(1).max()],
                                      [s.delta,s.low,s.high,s.omit_low,s.omit_high],atol=1e-9)
    for s in effects[effects.world==w].itertuples():
        a=daily.loc[w,s.control,s.mode][s.metric].values
        b=daily.loc[w,s.ref,s.refmode][s.metric].values
        def calc(idx):
            x,y=a[idx].mean(axis=-1),b[idx].mean(axis=-1)
            return 100*(x-y)/y if s.metric=='air' else x-y
        np.testing.assert_allclose([calc(np.arange(90)),*np.percentile(calc(draw),[2.5,97.5]),calc(om).min(),calc(om).max()],
                                   [s.delta,s.low,s.high,s.omit_low,s.omit_high],atol=1e-9)
    print(w,'every command, PI recurrence, date estimates and uncertainty checks passed')
