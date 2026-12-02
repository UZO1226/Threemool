"""Evaluate state separation and the ranking of matched counterfactual responses."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from probe import ARMS, CONDITIONS, HERE, OUT, PATHS


def ranks(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]


def separation(values, high):
    a,b=values[high],values[~high]
    if min(len(a),len(b))<2:
        return np.nan
    sd=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return (a.mean()-b.mean())/sd if sd>0 else np.nan


def main():
    rows=[]
    for condition in CONDITIONS:
        for path in PATHS:
            with np.load(OUT/f'{condition}_{path}.npz') as z:
                nh,truth,scores=z['nh'],z['delta'],z['score']
            for stage in range(7):
                x,y=nh[:,stage],truth[:,stage]
                high=x>.3
                for arm_index,arm in enumerate(ARMS):
                    for seed,v in enumerate(scores[arm_index,:,:,stage]):
                        rows.append(dict(condition=condition,path=path,stage=stage,arm=arm,seed=seed,
                                         high=high.sum(),low=(~high).sum(),
                                         state_smd=separation(v[:,0],high),rank=ranks(v[:,1]-v[:,2],y),
                                         nh_rank=ranks(x,y)))
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/'by_stage.csv',index=False)
    keys=['condition','path','seed','arm']
    fields=['state_smd','rank','nh_rank']
    later=frame.query('stage>0').groupby(keys)[fields]
    means=later.mean().where(later.count()>=4).reset_index()
    means.to_csv(HERE/'by_seed.csv',index=False)
    idx=np.random.default_rng(1106).integers(16,size=(10000,16))
    summary=[]
    for (c,p),g in means.groupby(['condition','path']):
        f=g.query("arm=='full'").set_index('seed').sort_index()
        b=g.query("arm=='frozen'").set_index('seed').sort_index()
        state_valid=f.state_smd.notna()
        rank_valid=f['rank'].notna()&b['rank'].notna()&f.nh_rank.notna()
        state=(f.state_smd>=.5)
        d=(f['rank']-b['rank']).to_numpy()
        rank_ok=(f['rank']>=.3)&(d>=.05)&(f['rank']-f.nh_rank>=.05)
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        summary.append(dict(condition=c,path=p,state_valid=state_valid.sum(),rank_valid=rank_valid.sum(),
                            separated=state.sum(),rank_pass=rank_ok.sum(),smd=f.state_smd.median(),
                            full_rank=f['rank'].median(),frozen_rank=b['rank'].median(),
                            nh_rank=f.nh_rank.median(),mean_rank_gain=d.mean(),seed_lo=lo,seed_hi=hi))
    table=pd.DataFrame(summary)
    table.to_csv(HERE/'summary.csv',index=False)
    primary=table.query("path=='neutral'")
    def verdict(column,valid):
        if not (primary[valid]==16).all():return 'insufficient'
        return 'supported' if (primary[column]>=12).all() else 'below criterion'
    result=dict(state_separation=verdict('separated','state_valid'),
                added_action_ranking=verdict('rank_pass','rank_valid'))
    (HERE/'verdict.json').write_text(json.dumps(result,indent=2)+'\n')
    print(primary.to_string(index=False),result,sep='\n')


if __name__=='__main__':
    main()
