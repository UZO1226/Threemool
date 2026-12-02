"""Check the registered, stage-adjusted calibration on reciprocal fit periods."""
import json
import numpy as np
import pandas as pd

from replay_cross import HERE, OUT, SOURCE, START, base


def read(family,period):
    flows=[];predictions=[];baselines=[]
    for fit in base.FITS:
        with np.load(OUT/f'{family}_{period}_{fit}.npz') as z,np.load(SOURCE/f'{period}_{fit}.npz') as source:
            dates=z['day']
            np.testing.assert_array_equal(dates,source['day'])
            flows.append(z['neutral_air'].mean((2,3)))
            predictions.append(z['paths'].mean((3,4)))
            baselines.append(z['neutral'].mean((2,3)))
            state=source['state'][:,:,0]
            history=source['zone'].sum(-1)
    recorded, *donors=np.mean(predictions,axis=0)
    obs=state[:,START[:,None]+np.arange(1,13)].mean(-1)
    q=history[:,START[:,None]+np.arange(12)].mean(-1)
    mean_flow=np.mean(flows,axis=0)
    assert (mean_flow>0).all()
    gap=100*(q/mean_flow-1)
    neutral=np.mean(baselines,axis=0)
    gain=np.abs(np.stack(donors)-obs).mean(0)-np.abs(recorded-obs)
    if family=='A':
        earlier=pd.read_csv(base.ROOT/'e1123/windows.csv')
        for key,arr in [('observed',obs),('recorded',recorded),('neutral',neutral),('gap_pct',gap),('fake_gain',gain)]:
            old=earlier[earlier.period==period].pivot(index='day',columns='stage',values=key)
            np.testing.assert_array_equal(dates,old.index)
            np.testing.assert_allclose(arr,old,atol=1e-10,rtol=0)
    return dates,dict(observed=obs,recorded=recorded,neutral=neutral,gap=gap,donor_gain=gain)


def samples(dates):
    offset=(dates.astype('datetime64[D]')-np.datetime64(dates[0])).astype(int)
    length=int(offset[-1]+1)
    blocks=np.random.default_rng(1123).integers(length,size=(399,(length+3)//4,1))
    yield np.arange(len(dates))
    for draw in ((blocks+np.arange(4))%length).reshape(399,-1)[:,:length]:
        yield np.repeat(np.arange(len(dates)),np.bincount(draw,minlength=length)[offset])


def estimate(data,ids):
    def center(a):
        z=a[ids]
        return (z-z.mean(0)).ravel()
    x=data['recorded']-data['neutral']
    y=data['observed']-data['neutral']
    xx,yy=center(x),center(y)
    def slope(v):
        den=v@v
        return (v@yy)/den if den>0 else np.nan
    n=len(x)
    fake=[slope(center(np.roll(x,-s,axis=0))) for s in (n//4,n//2,3*n//4)]
    A=np.column_stack([center(data['recorded']),center(data['neutral'])])
    coeff,_,rank,sv=np.linalg.lstsq(A,center(data['observed']),rcond=None)
    if rank<2:coeff[:]=np.nan
    gap=data['gap'][ids];low=gap < -5;mid=abs(gap)<=5
    def contrast(v):
        return v[ids][low].mean()-v[ids][mid].mean() if low.any() and mid.any() else np.nan
    return dict(slope=slope(xx),placebo=np.mean(fake),b_rec=coeff[0],b_neu=coeff[1],
                low_mid_y=contrast(y),low_mid_x=contrast(x),signal_sd=xx.std(),rank=rank,
                condition=sv[0]/sv[-1],shift1=fake[0],shift2=fake[1],shift3=fake[2],
                low_count=int(low.sum()),mid_count=int(mid.sum()),bias=(y-x)[ids].mean(),
                gap=gap.mean(),fake_air_mae_gain=data['donor_gain'][ids].mean())


def main():
    rows=[];windows=[];all_stats={}
    for family in ('A','B'):
        for period in ('held','dev_raw'):
            dates,data=read(family,period)
            draws=pd.DataFrame([estimate(data,ids) for ids in samples(dates)])
            stats={}
            for name,col in draws.items():
                valid=col.iloc[1:].dropna()
                stats[name]=(col[0],*valid.quantile([.025,.975]).to_numpy(),len(valid))
                rows.append((family,period,name,*stats[name]))
            all_stats[family,period]=stats
            for i,day in enumerate(dates):
                for s in range(5):
                    windows.append((family,period,day,s+1,*[v[i,s] for v in data.values()]))
    ref=all_stats['A','dev_raw'];trial=all_stats['B','held']
    np.testing.assert_allclose([ref['slope'][0],ref['placebo'][0]],[1.104,-.097],atol=.00051)
    ref_sd=ref['signal_sd'][0]
    def verdict(s):
        _,lo,hi,n=s['slope']
        pl=s['placebo'];rec=s['b_rec'];neu=s['b_neu']
        weak=s['signal_sd'][0]<.5*ref_sd and hi-lo>1.5
        if min(n,pl[3],rec[3],neu[3])!=399:return 'incomplete'
        if weak:return 'weak_signal'
        if not pl[1]<=0<=pl[2]:return 'shift_control_failed'
        if lo>=.5 and hi<=2 and rec[1]>0 and neu[1]<=0<=neu[2]:return 'supported'
        return 'not_repeated' if lo<=0<=hi else 'inconclusive'
    result={'A_late':verdict(ref),'B_early':verdict(trial),
            'relative_signal_sd':float(trial['signal_sd'][0]/ref_sd)}
    result['two_period_candidate']=all(result[k]=='supported' for k in ('A_late','B_early'))
    pd.DataFrame(rows,columns=['family','period','metric','point','lo','hi','valid']).to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(windows,columns=['family','period','day','stage',*data.keys()]).to_csv(OUT/'windows.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
