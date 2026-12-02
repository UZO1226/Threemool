"""Compute paired endpoint, window-mean and midnight errors on recorded trajectories."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay import OUT, START, base

HERE=Path(__file__).resolve().parent
FITS=base.FITS


def interval(dates,values):
    offsets=(dates.astype('datetime64[D]')-np.datetime64(dates[0])).astype(int)
    length=int(offsets[-1])+1
    rng=np.random.default_rng(1122)
    starts=rng.integers(length,size=(399,(length+3)//4,1))
    blocks=((starts+np.arange(4))%length).reshape(399,-1)[:,:length]
    weights=np.stack([np.bincount(b,minlength=length)[offsets] for b in blocks])
    assert (weights.sum(1)>0).all()
    lo,hi=np.quantile((weights@values)/weights.sum(1),[.025,.975])
    return values.mean(),lo,hi


def main():
    with np.load(OUT/'train_0.npz') as z:
        train_nh=z['state'][:,:,0]
    rows=[];fit_rows=[];audits=[];daily=[];verdict={}
    for period in ('train','held','dev_raw'):
        bank={k:[] for k in ('recorded','neutral','free','control')}
        for fit in FITS:
            with np.load(OUT/f'{period}_{fit}.npz') as z:
                dates=z['day'];nh=z['state'][:,:,0];flags=z['mismatch']
                for k,v in bank.items():
                    axis=2 if k in ('recorded','neutral') else 1
                    v.append(z[k].mean(axis))
        # Members are averaged within each fit, then each fit receives equal weight.
        rec,neutral,free,ctrl=[np.mean(v,axis=0) for v in bank.values()]
        tod=(train_nh.sum(0)-nh)/(len(train_nh)-1) if period=='train' else np.broadcast_to(train_nh.mean(0),nh.shape)
        verdict[period]={}
        for day,f in zip(dates,flags):
            audits.append((period,day,int(f[:95].sum()),bool(f[:95].mean()>.05),bool(f[-1])))
        def store(h,name,values,subset=None):
            ds=dates if subset is None else dates[subset]
            assert len(ds)==len(values) and np.isfinite(values).all()
            stat=interval(ds,values)
            rows.append((period,h,name,len(ds),*stat))
            daily.extend((period,h,name,d,float(v)) for d,v in zip(ds,values))
            return stat
        for h in (12,24):
            label=f'{h//4}h'
            t=START+h
            truth=nh[:,t]
            models={'recorded':rec[:,:,h-1], 'persistence':nh[:,START],'clock':tod[:,t],
                    'neutral':neutral[:,:,h-1],'morning_replay':free[:,t-1]}
            errs={k:np.abs(v-truth).mean(1) for k,v in models.items()}
            for k,v in errs.items():store(label,k,v)
            for k in ('persistence','clock','neutral','morning_replay'):
                _,lo,hi=store(label,k+'_minus_recorded',errs[k]-errs['recorded'])
                if k=='persistence':
                    verdict[period][label]='기록 재생 우세' if lo>0 else '지속 우세' if hi<0 else '미결'
            stack=np.array(bank['recorded'])[:,:,:,h-1]
            store(label,'fit_sd',stack.std(0).mean(1))
            for i,fit in enumerate(FITS):
                v=np.abs(stack[i]-truth).mean(1)
                fit_rows.append((period,label,fit,*interval(dates,v)))
            idx=START[:,None]+np.arange(1,h+1)
            avg_err=np.abs(rec[:,:,:h].mean(-1)-nh[:,idx].mean(-1)).mean(1)
            store(label,'window_mean_error',avg_err)
            if h==12 and period!='train':
                signals=[]
                for fit in FITS:
                    with np.load(base.OUT/f'{period}_{fit}.npz') as z:
                        tr=z['trace'][:6,:,:,1]
                    response=np.stack([(tr[j+1,:,s:s+h]-tr[0,:,s:s+h]).mean(-1)
                                       for j,s in enumerate(START)],axis=1)
                    signals.append(response.reshape(len(dates),5,5).mean(1))
                scale=np.abs(np.mean(signals,axis=0)).mean(1)
                store(label,'cut_window_magnitude',scale)
                verdict[period]['window_error_over_cut']=float(avg_err.mean()/scale.mean())
        store('day','recorded_path_mae',np.abs(free[:,:95]-nh[:,1:]).mean(1))
        store('day','neutral_path_mae',np.abs(ctrl[:,:95]-nh[:,1:]).mean(1))
        ids=np.flatnonzero(np.diff(dates.astype('datetime64[D]'))==np.timedelta64(1,'D'))
        target=nh[ids+1,0]
        err_r=np.abs(free[ids,95]-target);err_n=np.abs(ctrl[ids,95]-target)
        store('midnight','recorded',err_r,ids)
        store('midnight','neutral',err_n,ids)
        store('midnight','neutral_minus_recorded',err_n-err_r,ids)
    pd.DataFrame(rows,columns=['period','horizon','metric','days','mean','lo','hi']).to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(fit_rows,columns=['period','horizon','fit','mae','lo','hi']).to_csv(HERE/'fits.csv',index=False)
    pd.DataFrame(daily,columns=['period','horizon','metric','day','value']).to_csv(OUT/'daily.csv',index=False)
    pd.DataFrame(audits,columns=['period','day','changed_steps','above_5pct','bridge_step_changed']).to_csv(HERE/'air_check.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,ensure_ascii=False,indent=2)+'\n')
    print(verdict)


if __name__=='__main__':main()
