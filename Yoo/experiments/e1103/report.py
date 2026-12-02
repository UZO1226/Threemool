"""Separate date-level uncertainty, surrogate fitting variability, and policy seeds."""
import json

import numpy as np
import pandas as pd

from crossed import HERE, OUT, SEEDS, T

METRICS=['save_pct','nh','nh_min','do_min']


def ci(values):
    return tuple(np.quantile(values,[.025,.975]))


def main():
    policies=json.loads((OUT/'policies.json').read_text())
    dates=None
    arms={}
    for variant in ['A','B']:
        fits=[]
        for seed in SEEDS:
            with np.load(OUT/f'{variant}_{seed}.npz') as z:
                if dates is None:dates=z['day'];codes=list(z['codes'])
                np.testing.assert_array_equal(dates,z['day'])
                np.testing.assert_array_equal(codes,z['codes'])
                m=z['metrics']
                relative=T.rules.relative(m,m[:,codes.index('111'):codes.index('111')+1])
                fits.append(relative.mean((0,3)))   # code, date, metric
        arms[variant]=np.stack(fits)
    rng=np.random.default_rng(1103)
    fit_idx=rng.integers(8,size=(10000,8))
    costs=[];daily=[];policy=[];policy_fit=[];rules=[];seed_deltas=[];truth={}
    for group,(exposed,other,sl) in enumerate([('A','B',slice(0,27)),('B','A',slice(27,54))],4):
        arms_in=arms[exposed][:,:,sl,:]
        arms_out=arms[other][:,:,sl,:]
        starts=rng.integers(27,size=(10000,7,1))
        day_idx=((starts+np.arange(4))%27).reshape(10000,-1)[:,:27]
        for target,first,last in [('broaden','wide','002'),('base','002','111')]:
            inside=arms_in[:,codes.index(first),:,1]-arms_in[:,codes.index(last),:,1]
            outside=arms_out[:,codes.index(first),:,1]-arms_out[:,codes.index(last),:,1]
            diff=outside-inside
            ds=diff.mean(1);dv=diff.mean(0)
            slo,shi=ci(ds[fit_idx].mean(1));dlo,dhi=ci(dv[day_idx].mean(1))
            costs.append(dict(group=group,target=target,inside=inside.mean(),outside=outside.mean(),
                              change=diff.mean(),seed_lo=slo,seed_hi=shi,day_lo=dlo,day_hi=dhi,
                              passes=bool(diff.mean()>=.02 and min(slo,dlo)>0)))
            for s,si in enumerate(SEEDS):
                seed_deltas.append(dict(group=group,target=target,fit_seed=si,change=ds[s]))
                daily.extend(dict(group=group,target=target,fit_seed=si,day=d,inside=v,outside=w)
                             for d,v,w in zip(dates[sl],inside[s],outside[s]))
        for exposure,arr in [('included',arms_in),('excluded',arms_out)]:
            avg=arr.mean(2)
            pooled=avg.mean(0)
            ok=T.rules.physical(pooled)
            for j,c in enumerate(codes):
                rules.append(dict(group=group,exposure=exposure,code=c,passes=bool(ok[j]),**dict(zip(METRICS,pooled[j]))))
            for row in policies:
                j=codes.index(row['code'])
                policy.append(dict(group=group,exposure=exposure,**row,passes=bool(ok[j])))
                for k,s in enumerate(SEEDS):
                    policy_fit.append(dict(group=group,exposure=exposure,fit_seed=s,**row,passes=bool(T.rules.physical(avg[k,j]))))
    costs=pd.DataFrame(costs)
    costs.to_csv(HERE/'exposure.csv',index=False)
    pd.DataFrame(seed_deltas).to_csv(HERE/'fit_effects.csv',index=False)
    pd.DataFrame(rules).to_csv(HERE/'rules.csv',index=False)
    pd.DataFrame(daily).to_csv(OUT/'day_contrasts.csv',index=False)
    pol=pd.DataFrame(policy)
    pol.to_csv(OUT/'policy_decisions.csv',index=False)
    pf=pd.DataFrame(policy_fit)
    pf.groupby(['group','exposure','arm','fit_seed']).passes.sum().to_csv(HERE/'policy_by_fit.csv')
    paired=pol.pivot(index=['group','arm','seed'],columns='exposure',values='passes').reset_index()
    paired['gained']=paired.excluded&~paired.included
    paired['lost']=paired.included&~paired.excluded
    pt=paired.groupby(['group','arm'])[['included','excluded','gained','lost']].sum()
    pt.to_csv(HERE/'policy_counts.csv')
    truth['exposure_groups']=costs.query("target=='broaden' and passes").group.tolist()
    truth['net_learned_passes']={str(g):int(pt.loc[(g,'full'),'excluded']-pt.loc[(g,'frozen'),'excluded']) for g in [4,5]}
    truth['learned_candidate']=min(truth['net_learned_passes'].values())>=3
    (HERE/'verdict.json').write_text(json.dumps(truth,indent=2)+'\n')
    print(costs.to_string(index=False),pt.to_string(),truth,sep='\n')


if __name__=='__main__':
    main()
