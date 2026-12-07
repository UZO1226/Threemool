"""Compute alert-weighted paired effects while resampling whole dates within each block."""
from pathlib import Path
import csv
import json
import os
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1277_OUT',root/'e1277'))


def save(name,rows):
    with (out/name).open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def describe(numerator,denominator,draw,omit):
    def ratio(idx):
        n=numerator[idx].sum(axis=-1)
        d=denominator[idx].sum(axis=-1)
        return np.divide(n,d,out=np.full(np.shape(n),np.nan),where=d>0)
    samples=ratio(draw)
    interval=np.percentile(samples,[2.5,97.5]) if np.isfinite(samples).all() else (np.nan,np.nan)
    omitted=ratio(omit)
    return dict(mean=ratio(np.arange(90)).item(),low=interval[0],high=interval[1],
                omit_low=omitted.min(),omit_high=omitted.max())


def main():
    with np.load(root/'e1260/locked.npz') as z:
        days,blocks=z['days'][23:],z['blocks'][23:]
    groups=[np.flatnonzero(blocks==b) for b in np.unique(blocks)]
    rng=np.random.default_rng(0)
    draw=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    omit=np.array([np.delete(np.arange(90),i) for i in range(90)])
    effects,events,daily,follow=[],[],[],[]
    gates={}
    for w in ('v11','past148'):
        with np.load(out/f'{w}.npz') as z:
            paths,score,keys=z['paths'],z['score'],z['keys']
            np.testing.assert_array_equal(z['days'],days)
        d=keys[:,0]//5
        source=np.load(root/'e1276'/f'{w}.npz')
        np.testing.assert_array_equal(keys,source['keys'][source['keys'][:,1]<=83])
        source.close()
        all_metrics={}
        arm_ids={'P':0,'S':1,'R':2}
        for group,keep in [('all',np.ones(len(d),bool)),('high',score>=.25),('low',score<.25)]:
            day=d[keep]
            def total(v):
                return np.bincount(day,weights=v.astype(float),minlength=90)
            ones=total(np.ones(len(day)))
            tr=paths[:,keep]
            for horizon,window in [('first',slice(0,4)),('later',slice(4,12)),('all',slice(0,12))]:
                segment=tr[:,:,window,:]
                air=segment[:,:,:,0].sum(2)/4
                nh=segment[:,:,:,1]>4
                do=segment[:,:,:,2]>2
                ev=nh.any(2)
                for a,b in [('R','P'),('R','S'),('P','S')]:
                    i,j=arm_ids[a],arm_ids[b]
                    meta=dict(world=w,group=group,period=horizon,comparison=a+'-'+b)
                    prev=ev[j]&~ev[i]
                    induced=ev[i]&~ev[j]
                    events.append(dict(**meta,n=len(day),prevented=prev.sum(),induced=induced.sum(),
                                       both=(ev[i]&ev[j]).sum(),neither=(~ev[i]&~ev[j]).sum()))
                    if horizon=='first':
                        later=(tr[i,:,4:,1]>4).any(1)
                        follow.append(dict(**meta,prevented=prev.sum(),later_event=(later&prev).sum(),
                                           clear_through_12=(~later&prev).sum()))
                    values={'air':air[i]-air[j],'air_percent':100*(air[i]-air[j]),
                            'nh4_min':15*(nh[i].sum(1)-nh[j].sum(1)),
                            'do_min':15*(do[i].sum(1)-do[j].sum(1)),
                            'net_prevention':prev.astype(float)-induced}
                    for metric,v in values.items():
                        den=total(air[j]) if metric=='air_percent' else ones
                        num=total(v)
                        stats=describe(num,den,draw,omit)
                        effects.append(dict(**meta,metric=metric,**stats))
                        if group=='all':
                            all_metrics[horizon,a+b,metric]=stats
                            for k,date in enumerate(days):
                                daily.append(dict(**meta,metric=metric,date=date,numerator=num[k],denominator=den[k]))
        g=all_metrics
        joint={arm:bool(g['all',arm,'air_percent']['mean']<=-1 and g['all',arm,'do_min']['mean']<=0
                        and g['all',arm,'nh4_min']['mean']<=0) for arm in ('RP','RS')}
        gates[w]=dict(durable=bool(g['first','RP','air']['mean']>0 and g['all','RP','net_prevention']['low']>0),
                      joint=joint)
    for name,rows in [('effects.csv',effects),('events.csv',events),('follow.csv',follow),('daily.csv',daily)]:
        save(name,rows)
    with (out/'gates.json').open('x') as stream:
        json.dump(gates,stream,indent=2)
    print(gates)


if __name__=='__main__':
    main()
