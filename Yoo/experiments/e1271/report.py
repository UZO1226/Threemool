"""Report 90-day paired effects and the support for equal pre-onset additions."""
from pathlib import Path
import csv
import os
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1271_OUT',root/'e1271'))
keys=('air_m3','nh4_min','do_min')


def save(name,rows):
    with (out/name).open('x') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    daily,effects,events=[],[],[]
    with np.load(root/'e1260/locked.npz') as z:
        days,blocks=z['days'][23:],z['blocks'][23:]
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for g in [np.flatnonzero(blocks==b) for b in np.unique(blocks)]])
    for world in ('v11','past148'):
        with np.load(root/'e1269'/f'{world}_reference.npz') as z:
            base=z['trace']
        with np.load(out/f'{world}.npz') as z:
            np.testing.assert_array_equal(days,z['day'])
            ids,end,arms,traces,amount=[z[k] for k in ('ids','event','arms','trace','amount')]
        values={}
        for arm,tr in zip(arms,traces):
            full=base.copy()
            full[ids]=tr
            perpath=np.column_stack((full[:,:,0].sum(1)/4,15*(full[:,:,1]>4).sum(1),15*(full[:,:,2]>2).sum(1)))
            values[arm]=perpath.reshape(90,5,3).mean(1)
            for day,v in zip(days,values[arm]):
                daily.append(dict(world=world,arm=arm,day=day,**dict(zip(keys,v))))
            for i,(ep,e) in enumerate(zip(ids,end)):
                period=slice(e-3,e+1)
                events.append(dict(world=world,arm=arm,day=days[ep//5],member=ep%5,onset=e,
                                   available_m3=amount[i].sum()/4,
                                   added_m3=(tr[i,period,0]-base[ep,period,0]).sum()/4,
                                   prevented=int(tr[i,e,1]<=4),clear_to_end=int(np.all(tr[i,e:,1]<=4))))
        pairs=[(a,'baseline') for a in arms[1:]]
        pairs.extend((k+'_early',k+'_late') for k in ('max','add','move','feedback'))
        pairs.extend(('feedback_'+k,'move_'+k) for k in ('early','late'))
        for arm,ref in pairs:
            diff=values[arm]-values[ref]
            lo,hi=np.percentile(diff[draws].mean(1),[2.5,97.5],axis=0)
            for j,k in enumerate(keys):
                effects.append(dict(world=world,arm=arm,ref=ref,metric=k,delta=diff[:,j].mean(),
                                    low=lo[j],high=hi[j],less=(diff[:,j]<-1e-7).sum(),more=(diff[:,j]>1e-7).sum()))
    for file,rows in [('events.csv',events),('daily.csv',daily),('effects.csv',effects)]:
        save(file,rows)

if __name__=='__main__':
    main()
