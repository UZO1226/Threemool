"""Pair by developmental date and retain the 90-day and event-only denominators."""
import csv
import os
from pathlib import Path
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1270_OUT',root/'e1270'))
metrics=('air_m3','nh4_min','do_min')


def summarize(tr):
    episode=np.column_stack((tr[:,:,0].sum(1)*.25,(tr[:,:,1]>4).sum(1)*15,(tr[:,:,2]>2).sum(1)*15))
    return episode.reshape(-1,5,3).mean(1)


def save(name,rows):
    with (out/name).open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    with np.load(root/'e1260/locked.npz') as z:
        days,blocks=z['days'][23:],z['blocks'][23:]
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for g in [np.flatnonzero(blocks==b) for b in np.unique(blocks)]])
    daily,effects,events=[],[],[]
    for world in ('v11','past148'):
        with np.load(root/'e1269'/f'{world}_reference.npz') as z:
            reference=z['trace']
        with np.load(out/f'{world}.npz') as z:
            np.testing.assert_array_equal(z['day'],days)
            starts,ends,leads,traces=z['start'],z['event'],z['lead'],z['trace']
        values={'reference':summarize(reference)}
        eligible=np.flatnonzero(ends>=0)
        for name,tr in [('reference',reference)]+[(str(k),v) for k,v in zip(leads,traces)]:
            values[name]=summarize(tr)
            if name=='reference':
                start=np.full(len(ends),-1)
            else:
                start=starts[np.flatnonzero(leads==int(name))[0]]
            for d,row in zip(days,values[name]):
                daily.append(dict(world=world,lead=name,day=d,**dict(zip(metrics,row))))
            for ep in eligible:
                e=ends[ep]
                s=start[ep]
                volume=0. if s<0 else .25*(tr[ep,s:s+4,0]-reference[ep,s:s+4,0]).sum()
                events.append(dict(world=world,lead=name,day=days[ep//5],member=ep%5,onset=e,start=s,
                                   pulse_extra_m3=volume,prevented=int(tr[ep,e,1]<=4),
                                   next_hour_min=15*(tr[ep,e+1:e+5,1]>4).sum()))
        contrasts=[(str(k),'reference') for k in leads]+[(str(k),str(k-15)) for k in leads[1:]]+[('60','0')]
        for a,b in contrasts:
            delta=values[a]-values[b]
            low,high=np.percentile(delta[draws].mean(1),[2.5,97.5],axis=0)
            for i,k in enumerate(metrics):
                effects.append(dict(world=world,lead=a,baseline=b,metric=k,delta=delta[:,i].mean(),
                                    low=low[i],high=high[i],down=(delta[:,i]<0).sum(),up=(delta[:,i]>0).sum()))
    for file,rows in [('daily.csv',daily),('effects.csv',effects),('events.csv',events)]:
        save(file,rows)

if __name__=='__main__':
    main()
