"""Retain the factual violation denominators and pair results by calendar date."""
import csv
from pathlib import Path
import os
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1268_OUT',root/'e1268'))
def save(name,rows):
    with (out/name).open('x') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def main():
    with np.load(root/'e1260/locked.npz') as z:
        days=z['days'][23:]
        blocks=z['blocks'][23:]
    rng=np.random.default_rng(0)
    ix=np.column_stack([rng.choice(g,(3000,len(g))) for g in [np.flatnonzero(blocks==j) for j in range(1,5)]])
    daily,operations,capacity,byday=[],[],[],[]
    for w in ('v11','past148'):
        with np.load(out/f'{w}.npz') as z:
            np.testing.assert_array_equal(days,z['day'])
            event=z['event']
            ep,t=z['index'].T
            trial=z['levels'][:,:-1]
            arm_names=z['arms']
            trace=z['trace']
            previous=np.column_stack((z['initial'],trace[0,:,:-1,1]))
        nh_ok=trial[:,:,0]<=4
        safe=nh_ok&(trial[:,:,1]<=2)
        for label,mask in [('all',np.ones(len(ep),bool)),('new',previous[ep,t]<=4),('ongoing',previous[ep,t]>4)]:
            cols=np.column_stack([np.bincount(ep[mask&flag]//5,minlength=len(days)) for flag in
                    [np.ones(len(ep),bool),~nh_ok.any(1),nh_ok.any(1)&~safe.any(1),safe.any(1),~nh_ok[:,-1]]])
            for d,row in zip(days,cols):
                byday.append(dict(world=w,phase=label,day=d,**dict(zip(('total','no_nh','nh_only','both','max_fails'),row))))
            total,bad,trade,both,maxfail=cols.sum(0)
            b=cols[ix].sum(1)
            keep=b[:,0]>0
            ci=np.percentile(100*b[keep,1]/b[keep,0],[2.5,97.5]) if keep.any() else [np.nan,np.nan]
            capacity.append(dict(world=w,phase=label,total=total,no_nh=bad,nh_only=trade,both=both,
                                 max_fails=maxfail,pct=100*bad/total if total else np.nan,low=ci[0],high=ci[1],
                                 valid_draws=keep.sum()))
        eligible=np.flatnonzero(event>=0)
        for a,arm in enumerate(arm_names):
            tr=trace[a]
            epvalues=np.column_stack((tr[:,:,0].sum(1)/4,15*(tr[:,:,1]>4).sum(1),
                                      15*(tr[:,:,2]>2).sum(1)))
            values=epvalues.reshape(len(days),5,3).mean(1)
            if a==0:
                base=values.copy()
            delta=values-base
            d=delta.mean(0)
            ci=np.percentile(delta[ix].mean(1),[2.5,97.5],axis=0)
            for day,val in zip(days,values):
                daily.append(dict(world=w,arm=arm,day=day,air_m3=val[0],nh4_min=val[1],do_min=val[2]))
            prevented=int((tr[eligible,event[eligible],1]<=4).sum())
            altered=(abs(tr[:,:,0]-trace[0,:,:,0])>1e-7).any(1).sum()
            row=dict(world=w,arm=arm,eligible=len(eligible),prevented=prevented,altered_paths=altered)
            for k,key in enumerate(('air_m3','nh4_min','do_min')):
                row.update({key:values[:,k].mean(),'delta_'+key:d[k],'low_'+key:ci[0,k],'high_'+key:ci[1,k]})
            operations.append(row)
    for f,rows in [('daily.csv',daily),('operations.csv',operations),('grid_counts.csv',capacity),('grid_daily.csv',byday)]:
        save(f,rows)
if __name__=='__main__':
    main()
