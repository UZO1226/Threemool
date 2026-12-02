"""Paired operational thresholds and the error of summing isolated cuts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=Path('/home/jio/fcsrl_src/results/e1116')
FITS=(0,198,1,2,3,4,5,6)
RULES=('nh25','nh50','H25','H50','F25','F50')
MODES=('additive','fixed','closed')
METRICS=('air_pct','nh','nh_minutes','do_minutes')
LIMIT=np.array([1,.05,1860/432,720/432])


def read(cond):
    values=[];decisions=[];baseline=[]
    for fit in FITS:
        with np.load(OUT/f'{cond}_{fit}.npz') as z:
            v=z['metrics'];a=z['actions']
            assert v.shape==(19,135,4) and a.shape==(19,135,7)
            diff=v-v[:1]
            summed=np.einsum('pns,snk->pnk',a[7:13,:,1:].astype(float),diff[1:7])
            values.append(np.stack([summed,diff[7:13],diff[13:]]).reshape(3,6,27,5,4).mean(3))
            decisions.append(np.stack([a[7:13].sum(-1),a[13:].sum(-1),(a[7:13]!=a[13:]).sum(-1)]).reshape(3,6,27,5).mean(3))
            baseline.append(v[0,:,0].reshape(27,5).mean(1))
    return np.array(values),np.array(decisions),np.array(baseline)


def passed(point):
    return bool(point[0]>=LIMIT[0] and (point[1:]<=LIMIT[1:]).all())


def interval(v):
    b=v[1:][np.isfinite(v[1:])]
    return (v[0],*(np.quantile(b,[.025,.975]) if len(b) else [np.nan,np.nan]),len(b))


def main():
    rng=np.random.default_rng(1116)
    blocks=((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    draw=np.vstack([np.arange(27),blocks])
    weights=np.stack([np.bincount(x,minlength=27)/27 for x in draw])
    rows=[];contrasts=[];detail=[];counts=[];verdict={}
    for cond in ('held','dev_raw'):
        v,acts,base=read(cond)
        group=v[1:].mean(0)
        estimates=np.einsum('bd,mrdk->bmrk',weights,group)
        estimates[...,0]*=-100/(weights@base[1:].mean(0))[:,None,None]
        intervals={}
        for k,rule in enumerate(RULES):
            for j,mode in enumerate(MODES):
                stats=np.array([interval(x) for x in estimates[:,j,k].T])
                intervals[mode,rule]=dict(point_pass=passed(stats[:,0]),interval_pass=passed(np.r_[stats[0,1],stats[1:,2]]))
                for label,item in zip(METRICS,stats):rows.append((cond,mode,rule,label,*item))
            for name,l,r in [('closed_minus_sum',2,0),('closed_minus_fixed',2,1)]:
                for j,label in enumerate(METRICS):
                    contrasts.append((cond,rule,name,label,*interval(estimates[:,l,k,j]-estimates[:,r,k,j])))
            for idx,kind in enumerate(('neutral_schedule','closed_schedule','switches')):
                counts.append((cond,rule,kind,*interval(weights@acts[1:,idx,k].mean(0))))
        matches={}
        for start,tag in enumerate(('25','50')):
            data=estimates[:,2,start::2,:]
            common=np.min(data[...,0],axis=1)
            scale=np.divide(common[:,None],data[...,0],out=np.full_like(data[...,0],np.nan),
                            where=(common[:,None]>0)&(data[...,0]>0))
            nh=scale*data[...,1]
            group_stats={}
            for name,a in [('matched_air',np.where(common>0,common,np.nan)),('gain_F_over_NH',nh[:,0]-nh[:,2]),('gain_F_over_H',nh[:,1]-nh[:,2])]:
                stat=interval(a);contrasts.append((cond,'q'+tag,name,'air_pct' if name=='matched_air' else 'nh',*stat))
                group_stats[name]=stat
            matches[tag]=all(group_stats[k][1]>0 and group_stats[k][3]==399 for k in ('gain_F_over_NH','gain_F_over_H'))
        verdict[cond]={mode:{rule:intervals[mode,rule] for rule in RULES} for mode in MODES}
        verdict[cond]['F50_candidate']=bool(intervals['closed','F50']['point_pass'] and matches['50'])
        for f,fit in enumerate(FITS):
            vals=v[f].mean(2); vals[...,0]*=-100/base[f].mean()
            for i,mode in enumerate(MODES):
                for j,rule in enumerate(RULES):
                    detail.append((cond,fit,mode,rule,*vals[i,j],passed(vals[i,j])))
        np.savez_compressed(OUT/f'{cond}_report.npz',draw=draw,estimates=estimates,fit=FITS,mode=MODES,rule=RULES)
    cols=['point','lo','hi','valid']
    pd.DataFrame(rows,columns=['condition','mode','rule','metric',*cols]).to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(detail,columns=['condition','fit','mode','rule',*METRICS,'pass']).to_csv(HERE/'fits.csv',index=False)
    pd.DataFrame(contrasts,columns=['condition','rule','contrast','metric',*cols]).to_csv(HERE/'contrasts.csv',index=False)
    pd.DataFrame(counts,columns=['condition','rule','kind',*cols]).to_csv(HERE/'commands.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')


if __name__=='__main__':main()
