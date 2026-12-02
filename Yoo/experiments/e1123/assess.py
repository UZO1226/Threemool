"""Check NH4 contrasts by measured relative air use, day controls and covariate overlap."""
import json
import numpy as np
import pandas as pd

from paths import HERE, OUT, SOURCE, START, base


def read(name):
    air=[];path=[];neu=[]
    for fit in base.FITS:
        with np.load(OUT/f'{name}_{fit}.npz') as z,np.load(SOURCE/f'{name}_{fit}.npz') as src:
            np.testing.assert_array_equal(z['day'],src['day'])
            dates=z['day'];shifts=z['shift'][1:]
            air.append(z['neutral_air'].mean((2,3)))
            path.append(z['paths'].mean((3,4)))
            neu.append(src['neutral'][:,:,:,:12].mean((2,3)))
            state=src['state'][:,:,0];inflow=z['inflow']
            recorded_flow=src['zone'].sum(-1)[:,START[:,None]+np.arange(12)].mean(-1)
    neutral_air=np.mean(air,0);assert (neutral_air>0).all()
    pct=100*(recorded_flow-neutral_air)/neutral_air
    pred=np.mean(path,0);baseline=np.mean(neu,0)
    observed=state[:,START[:,None]+np.arange(1,13)].mean(-1)
    return dict(dates=dates,group=np.where(pct < -5,'low',np.where(pct > 5,'high','mid')),
                pct=pct,x=pred[0]-baseline,y=observed-baseline,
                fake_gain=np.abs(pred[1:]-observed).mean(0)-np.abs(pred[0]-observed),
                observed=observed,baseline=baseline,recorded=pred[0],shifts=shifts,
                start_nh=state[:,START],inflow=inflow)


def draws(dates):
    off=(dates.astype('datetime64[D]')-np.datetime64(dates[0])).astype(int)
    length=int(off[-1])+1
    starts=np.random.default_rng(1123).integers(length,size=(399,(length+3)//4,1))
    blocks=((starts+np.arange(4))%length).reshape(399,-1)[:,:length]
    yield np.arange(len(off))
    for block in blocks:
        yield np.repeat(np.arange(len(off)),np.bincount(block,minlength=length)[off])


def slope(x,y):
    return np.sum(x*y)/np.sum(x*x) if np.sum(x*x)>0 else np.nan


def describe(values):
    b=np.asarray(values[1:]);b=b[np.isfinite(b)]
    return (values[0],*(np.quantile(b,[.025,.975]) if len(b) else [np.nan,np.nan]),len(b))


def matched(d,scale,period):
    groups=d['group'].ravel()
    cov=np.column_stack([d['start_nh'].ravel(),d['inflow'].ravel()])
    treated=np.flatnonzero(groups=='low');other=np.flatnonzero(groups!='low')
    if not len(treated) or not len(other):return [],[]
    balance=(cov[treated].mean(0)-cov[other].mean(0))/scale
    pairs=[]
    if np.any(abs(balance)>.5):
        for i in treated:
            eligible=other[(other%5==i%5)&(other//5!=i//5)]
            delta=(cov[eligible]-cov[i])/scale
            keep=np.all(abs(delta)<=.5,axis=1)
            if keep.any():
                j=eligible[keep][np.argmin((delta[keep]**2).sum(1))]
                pairs.append((i,int(j)))
    rows=[];results=[]
    if pairs:
        t,c=np.asarray(pairs).T
        post=(cov[t]-cov[c]).mean(0)/scale
        y=d['y'].ravel();x=d['x'].ravel()
        for i,j in pairs:
            rows.append([period,d['dates'][i//5],d['dates'][j//5],1+i%5,y[i],y[j],x[i],x[j]])
        diff=(y[t]-y[c]).mean();remaining=len(np.unique(t//5));controls=len(np.unique(c))
    else:post=np.full(2,np.nan);diff=np.nan;remaining=controls=0
    results.append([period,*balance,bool(np.any(abs(balance)>.5)),len(treated),len(rows),
                    remaining,controls,*post,diff])
    return results,rows


def main():
    groups={name:read(name) for name in ('train','held','dev_raw')}
    train=groups['train']
    scale=np.array([train[k].std(ddof=1) for k in ('start_nh','inflow')])
    rows=[];windows=[];details=[];pairs=[];verdict={}
    for period,d in groups.items():
        x,y,g=d['x'],d['y'],d['group']
        b,p=matched(d,scale,period);details.extend(b);pairs.extend(p)
        shifted=np.stack([np.roll(x,-int(k),axis=0) for k in d['shifts']])
        samples={}
        for ids in draws(d['dates']):
            stats={}
            for tag in ('low','mid','high','all'):
                mask=(g[ids]==tag) if tag!='all' else np.ones(g[ids].shape,bool)
                a,b=x[ids][mask],y[ids][mask]
                for key,arr in [('x',a),('y',b),('y_minus_x',b-a),('gap_pct',d['pct'][ids][mask])]:
                    stats[tag,key]=np.mean(arr) if len(a) else np.nan
                stats[tag,'slope']=slope(a,b)
            a=x[ids];b=y[ids]
            stats['all','slope_intercept']=slope(a-a.mean(),b-b.mean())
            stats['all','shuffled_slope']=np.mean([slope(s[ids],b) for s in shifted])
            stats['all','fake_mae_minus_true']=d['fake_gain'][ids].mean()
            for k,v in stats.items():samples.setdefault(k,[]).append(v)
        bounds={k:describe(v) for k,v in samples.items()}
        counts={k:int(np.sum(g==k)) for k in ('low','mid','high')}
        for (tag,key),stat in bounds.items():
            mask=g==tag if tag!='all' else np.ones_like(g,bool)
            rows.append([period,tag,key,mask.sum(),mask.any(1).sum(),*stat])
        for i,date in enumerate(d['dates']):
            for j in range(5):
                windows.append([period,date,j+1,g[i,j],*[d[k][i,j] for k in ('pct','start_nh','inflow','observed','baseline','recorded','x','y','fake_gain')]])
        def above(k):
            v=bounds[k];return bool(v[1]>0 and v[3]==399)
        def below(k):
            v=bounds[k];return bool(v[2]<0 and v[3]==399)
        sh=bounds['all','shuffled_slope'];sl=bounds['low','slope']
        controls=bool(sh[3]==399 and sh[1]<=0<=sh[2] and above(('all','fake_mae_minus_true')))
        direction_low=counts['low']>=15 and above(('low','y'))
        direction_high=counts['high']>=15 and below(('high','y'))
        size=bool(counts['low']>=15 and sl[3]==399 and sl[1]>=.5 and sl[2]<=2)
        verdict[period]=dict(counts=counts,controls=controls,low_direction=direction_low,
            high_direction=direction_high,monotone=bool(bounds['low','y'][0]>bounds['mid','y'][0]>bounds['high','y'][0]),
            magnitude=size,direction_candidate=controls and direction_low and direction_high,
            magnitude_candidate=controls and size)
    pd.DataFrame(rows,columns=['period','group','metric','windows','days','point','lo','hi','valid']).to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(windows,columns=['period','day','stage','group','gap_pct','start_nh','inflow','observed','neutral','recorded','x','y','fake_gain']).to_csv(OUT/'windows.csv',index=False)
    pd.DataFrame(details,columns=['period','start_nh_smd','inflow_smd','trigger','eligible','matched','days','distinct_controls','post_nh_smd','post_inflow_smd','residual_diff']).to_csv(HERE/'balance.csv',index=False)
    pd.DataFrame(pairs,columns=['period','low_day','other_day','stage','low_y','other_y','low_x','other_x']).to_csv(OUT/'pairs.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict)


if __name__=='__main__':main()
