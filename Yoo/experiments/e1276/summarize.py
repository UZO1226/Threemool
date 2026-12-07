"""Count paired events and estimate alert-weighted differences with date resampling."""
from pathlib import Path
import os
import csv
import json
import numpy as np

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1276_OUT',root/'e1276'))


def save(name, rows):
    with (out/name).open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def fractions(num,den,idx):
    n = num[idx].sum(axis=-1)
    d = den[idx].sum(axis=-1)
    return np.divide(n,d,out=np.full(np.shape(n),np.nan),where=d>0)


def summarize_draws(point,samples):
    if not np.isfinite(samples).all():
        return dict(delta=float(point),low=np.nan,high=np.nan)
    low,high = np.percentile(samples,[2.5,97.5])
    return dict(delta=float(point),low=low,high=high)


def main():
    with np.load(root/'e1260/locked.npz') as z:
        days,blocks=z['days'][23:],z['blocks'][23:]
    rng=np.random.default_rng(0)
    groups=[np.flatnonzero(blocks==g) for g in np.unique(blocks)]
    draw=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    all_days=np.arange(90)
    omit=np.array([np.delete(all_days,i) for i in all_days])
    events,subsets,dailies=[],[],[]
    passes={}
    for w in ('v11','past148'):
        with np.load(out/f'{w}.npz') as z:
            keys,paths,scores=z['keys'],z['paths'],z['scores']
            np.testing.assert_array_equal(z['days'],days)
        member,start=keys.T
        day=member//5
        count=lambda value: np.bincount(day,weights=value.astype(float),minlength=len(days))
        with np.load(root/'e1275'/f'{w}_reachable.npz') as z:
            ref=z['trace']
            n=ref[:,23:87,1].astype(np.float32)
            elig=ref[:,24:88,6].astype(bool) & (n<4)
            assert elig.sum()==len(day) and elig[member,start-24].all()
            np.testing.assert_array_equal(paths[0],ref[member[:,None],start[:,None]+np.arange(4)])
        p,s=(paths[:,:,:,1]>4).any(axis=-1)
        weights={'prevented':(~p)&s,'induced':p&(~s),'both':p&s,'neither':(~p)&(~s)}
        counts={k:count(v) for k,v in weights.items()}
        total=count(np.ones_like(p))
        np.testing.assert_array_equal(sum(counts.values()),total)
        means={}
        for k,num,den in [('prevented_among_no_event',counts['prevented'],count(~p)),
                          ('net_prevented',counts['prevented']-counts['induced'],total)]:
            point=fractions(num,den,all_days)
            vals=summarize_draws(point,fractions(num,den,draw))
            means[k]=vals
            omissions=fractions(num,den,omit)
            events.append(dict(world=w,metric=k,n=len(day),**{i:int(v.sum()) for i,v in counts.items()},
                               **vals,omit_low=omissions.min(),omit_high=omissions.max()))
        air,nitrogen,oxygen=paths[:,:,:,:3].transpose(3,0,1,2)
        features=np.stack([air.sum(2)/4,15*(nitrogen>4).sum(2),15*(oxygen>2).sum(2)],axis=2)
        diff=features[0]-features[1]
        actor,pn,pd,sn,sd=scores.T
        a,b=air[:,:,0]/4500-1
        yoo=np.abs(actor-a)<np.abs(actor-b)
        lee=(pn<sn)&(pd<=sd)
        joint=yoo&lee
        results={}
        for name,mask in [('all',np.ones_like(joint)),('yoo',yoo),('lee',lee),('joint',joint),('rest',~joint)]:
            den=count(mask)
            for j,label in enumerate(('air','nh4','do')):
                num=count(diff[:,j]*mask)
                point=fractions(num,den,all_days)
                samples=fractions(num,den,draw)
                vals=summarize_draws(point,samples)
                results[name,label]=(point,samples)
                subsets.append(dict(world=w,selection=name,metric=label,n=int(mask.sum()),
                                    days=int((den>0).sum()),**vals))
            for i,date in enumerate(days):
                picked=(day==i)&mask
                dailies.append(dict(world=w,selection=name,date=date,n=int(picked.sum()),
                                    **{k:int((v & picked).sum()) for k,v in weights.items()},
                                    **dict(zip(('air','nh4','do'),diff[picked].sum(0)))))
        j,bs=results['joint','nh4']
        other,br=results['rest','nh4']
        interaction=summarize_draws(j-other,bs-br)
        subsets.append(dict(world=w,selection='joint_minus_rest',metric='nh4',
                            n=int(joint.sum()),days=int(len(set(day[joint]))),**interaction))
        passes[w]=dict(prevention_majority=bool(means['prevented_among_no_event']['low']>0.5),
                       selector=bool(np.isfinite(bs).all() and np.percentile(bs,97.5)<0 and
                                     interaction['high']<0 and results['joint','do'][0]<=0))
    save('events.csv',events)
    save('subsets.csv',subsets)
    save('days.csv',dailies)
    with (out/'gates.json').open('x') as f:
        json.dump(passes,f,indent=2)
    print(passes)


if __name__=='__main__':
    main()
