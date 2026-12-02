"""Paired daily differences for the deterministic screen and optional perturbation test."""
import sys
import numpy as np
import pandas as pd
from planner import HERE,OUT,timing


def main(mode):
    draws=[-1] if mode=='clean' else timing.DRAWS[1:]
    rows=[]; stages=[]; members=[]
    for w in ('raw','refit'):
        for s in ('train','dev'):
            effects=[]; policies=[]; changes=[]
            with np.load(timing.OUT/f'{w}_{s}_0_0.npz') as neutral:
                for draw in draws:
                    with np.load(OUT/f'{w}_{s}_{draw}.npz') as z:
                        np.testing.assert_array_equal(z['day'],neutral['day'])
                        a=z['metrics']
                        ref=neutral['metrics'][timing.DRAWS.index(draw)]
                        rel=a-ref[None]
                        rel[:,:,0]=100*(1-a[:,:,0]/ref[None,:,0])
                        n=len(ref)//5
                        bymember=rel.reshape(2,n,5,4)
                        effects.append(bymember[0]-bymember[1])
                        policies.append(bymember.mean(1))
                        marks=z['actions']
                        changes.append(marks[:,:,0]!=marks[:,:,1])
            for k,arm in enumerate(['planner','fixed']):
                for m,metrics in enumerate(np.mean(policies,axis=0)[k]):
                    members.append(dict(world=w,split=s,arm=arm,member=m,save=metrics[0],nh=metrics[1],
                                        nh_minutes=metrics[2],do_minutes=metrics[3]))
            day=np.mean(effects,axis=(0,2))
            starts=np.random.default_rng(247).integers(n,size=(5000,(n+3)//4))
            ix=((starts[:,:,None]+np.arange(4))%n).reshape(5000,-1)[:,:n]
            lo,hi=np.quantile(day[ix].mean(axis=1),[.025,.975],axis=0)
            saving,nh,nhm,dom=day.mean(0)
            count=np.sum(changes,axis=(0,1))
            for stage,value in enumerate(count):
                stages.append(dict(world=w,split=s,stage=stage,changes=value,total=len(draws)*n*5))
            rows.append(dict(world=w,split=s,save=saving,save_lo=lo[0],save_hi=hi[0],nh=nh,nh_lo=lo[1],nh_hi=hi[1],
                             nh_minutes=nhm,do_minutes=dom,do_lo=lo[3],do_hi=hi[3],changed=np.mean(changes),
                             peak_share=count.max()/count.sum() if count.sum() else 0.,
                             passed=int(saving>=.3 and lo[0]>0 and hi[1]<=.01 and hi[3]<=0)))
    for name,records in [('criteria',rows),('stages',stages),('members',members)]:
        pd.DataFrame(records).to_csv(HERE/f'{mode}_{name}.csv',index=False)
    print(sum(r['passed'] for r in rows))


if __name__=='__main__':
    main(sys.argv[1])
