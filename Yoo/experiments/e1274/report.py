"""Calculate date-paired simple effects, factorial contributions and controller contrasts."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1274_OUT',root/'e1274'))
controls=('full5_M','full5','linked_A')
modes=('floor','cap','rate','bounded','track')
metrics=('air','nh4','do')


def read(world,control,mode):
    old=mode in ('floor','bounded')
    run=root/'e1273'/f'{world}_{control}.npz' if old else out/f'{world}_{control}_{mode}.npz'
    with np.load(run) as z:
        if old:
            return z['days'],z['trace'][list(z['modes']).index(mode)]
        return z['day'],z['trace']


def resamples(blocks):
    rng=np.random.default_rng(0)
    groups=[np.flatnonzero(blocks==b) for b in np.unique(blocks)]
    draw=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    omit=np.array([np.delete(np.arange(len(blocks)),i) for i in range(len(blocks))])
    return draw,omit


def statistics(point,bootstrap,omissions):
    lo,hi=np.percentile(bootstrap,[2.5,97.5])
    return dict(delta=point,low=lo,high=hi,omit_low=omissions.min(),omit_high=omissions.max())


def compare(a,b,axis):
    x,y=a.mean(axis),b.mean(axis)
    delta=x-y
    delta[...,0]=100*(x[...,0]/y[...,0]-1)
    return delta


def main():
    with np.load(root/'e1260/locked.npz') as z:
        days=z['days'][23:]
        draws,omit=resamples(z['blocks'][23:])
    daily,factors,effects=[],[],[]
    for world in ('v11','past148'):
        v={}
        for c in controls:
            for mode in modes:
                labels,tr=read(world,c,mode)
                np.testing.assert_array_equal(days,labels)
                air,nh,do,cmd=tr[:,:,:4].transpose(2,0,1)
                paths=np.column_stack([air.sum(1)/4,(nh>4).sum(1)*15,(do>2).sum(1)*15])
                value=paths.reshape(90,5,3).mean(1)
                v[c,mode]=value
                for d,vals in zip(days,value):
                    daily.append(dict(world=world,control=c,mode=mode,day=d,**dict(zip(metrics,vals))))
            f,cap,rate,b=(v[c,m][:,1] for m in modes[:4])
            cap_part=((cap-f)+(b-rate))/2
            rate_part=((rate-f)+(b-cap))/2
            terms={'cap_only':cap-f,'rate_only':rate-f,'both':b-f,'cap_part':cap_part,
                   'rate_part':rate_part,'cap_minus_rate':cap_part-rate_part,'interaction':b-cap-rate+f}
            for name,d in terms.items():
                factors.append(dict(world=world,control=c,term=name,**statistics(d.mean(),d[draws].mean(1),d[omit].mean(1))))
        pairs=[('full5_M','track','linked_A',mode) for mode in ('bounded','track')]
        pairs+=[(c,'track',c,'bounded') for c in controls]
        pairs.append(('full5_M','track','full5','track'))
        for c,mode,ref,refmode in pairs:
            a,b=v[c,mode],v[ref,refmode]
            vals,boots,jack=compare(a,b,0),compare(a[draws],b[draws],1),compare(a[omit],b[omit],1)
            for j,key in enumerate(metrics):
                effects.append(dict(world=world,control=c,mode=mode,ref=ref,refmode=refmode,
                                    metric=key,**statistics(vals[j],boots[:,j],jack[:,j])))
    for n,rows in [('daily',daily),('factors',factors),('effects',effects)]:
        pd.DataFrame(rows).to_csv(out/f'{n}.csv',mode='x',index=False)


if __name__=='__main__':
    main()
