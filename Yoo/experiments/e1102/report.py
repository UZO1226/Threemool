"""Report training-prefix sensitivity within paired days, independently resampling periods."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=Path('/home/jio/fcsrl_src/results/e1102')
METRICS=['air_saved_pct','nh','nh_minutes','do_minutes']


def block_sample(rng,n):
    start=rng.integers(n,size=(10000,(n+3)//4,1))
    return ((start+np.arange(4))%n).reshape(10000,-1)[:,:n]


def interval(values):
    return np.quantile(values,[.025,.975])


def main():
    arms={}; forecasts=[]; dates=None
    for prefix in (108,148):
        for seed in (0,198):
            with np.load(OUT/f'p{prefix}_s{seed}.npz') as z:
                if dates is None:dates=z['day']
                np.testing.assert_array_equal(dates,z['day'])
                np.testing.assert_array_equal(z['draw'],range(24401,24409))
                np.testing.assert_array_equal(z['rules'],['t0.6','t0.3','111'])
                metrics=z['metrics'].copy()
                assert metrics.shape==(8,3,61,5,4)
                air=metrics[...,0]
                air[:]=100*(1-air/air[:,2:3])
                arms[prefix,seed]=metrics.mean(axis=(0,3))
                for source,pred in [('gbm',z['forecast'].mean(1)),('persistence',z['persistence'])]:
                    err=pred-z['measured']
                    for day,mae,bias in zip(dates,abs(err).mean(1),err.mean(1)):
                        forecasts.append(dict(prefix=prefix,seed=seed,day=day,source=source,
                                              period=4+int(day>=dates[27]),mae=mae,bias=bias))
    f=pd.DataFrame(forecasts)
    f.to_csv(OUT/'forecast_days.csv',index=False)
    f.groupby(['prefix','seed','source','period'])[['mae','bias']].mean().to_csv(HERE/'forecast.csv')
    rng=np.random.default_rng(1102)
    i4,i5=block_sample(rng,27),block_sample(rng,34)
    daily=[]; contrasts=[]; decision={}
    for seed in [0,198]:
        for target,(i,j) in {'broaden':(0,1),'base':(1,2)}.items():
            by_prefix=[]
            for p in [108,148]:
                val=arms[p,seed][i]-arms[p,seed][j]
                by_prefix.append(val)
                for t,(day,row) in enumerate(zip(dates,val)):
                    daily.append(dict(seed=seed,prefix=p,day=day,period=4+int(t>=27),target=target,**dict(zip(METRICS,row))))
            old,new=by_prefix
            delta=new-old
            gap108=old[27:].mean(0)-old[:27].mean(0)
            gap148=new[27:].mean(0)-new[:27].mean(0)
            d4,d5=delta[:27].mean(0),delta[27:].mean(0)
            boot=delta[27:][i5].mean(1)-delta[:27][i4].mean(1)
            for k,label in enumerate(METRICS):
                lo,hi=interval(boot[:,k]); dd=d5[k]-d4[k]
                contrasts.append(dict(seed=seed,target=target,metric=label,old4=old[:27,k].mean(),old5=old[27:,k].mean(),
                                    new4=new[:27,k].mean(),new5=new[27:,k].mean(),change4=d4[k],change5=d5[k],
                                    gap108=gap108[k],gap148=gap148[k],dd=dd,lo=lo,hi=hi))
                if label=='nh':
                    decision[f'{seed}_{target}']=dict(control_stable=bool(abs(d4[k])<=.03),
                                reversed=bool(gap148[k]<0),within_margin=bool(lo>=-.02 and hi<=.02),
                                shrink=bool(abs(d4[k])<=.03 and gap148[k]>=0 and dd<=-.04 and hi<0),
                                shrink_fraction=float(-dd/gap108[k]) if gap108[k]>0 else None)
    pd.DataFrame(daily).to_csv(OUT/'daily.csv',index=False)
    table=pd.DataFrame(contrasts)
    table.to_csv(HERE/'contrasts.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(table.query("metric=='nh'").to_string(index=False),json.dumps(decision),sep='\n')


if __name__=='__main__':
    main()
