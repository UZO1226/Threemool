"""Compare frozen ranking rules after matching their expected net saved air."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1114'))
import allocation as prev

OUT=prev.ROOT/'e1115'
METHODS=(*prev.METHODS,'cross_blend')
METRICS=('selected_air','selected_nh','retained','matched_air','matched_pct','matched_nh',
         'nh_gain','nh_per_pct','nh_minutes','do_minutes')
GROUPS=('nh_low','nh_high','negative_cost','other_cost')
DIAG=('share','in_window','later','net')


def inputs(c):
    dates,h,sig,y=prev.inputs(c)
    inside=[];after=[];mins=[];neutral=[]
    for f in prev.FITS:
        with np.load(OUT/f'{c}_{f}.npz') as z:
            np.testing.assert_array_equal(z['day'],dates)
            air=z['air']
            delta=(air[1]-air[0])*.25
            p=[]
            for j in range(1,7):
                assert not delta[:,j,:12*j].any()
                p.append(delta[:,j,12*j:12*(j+1)].sum(-1))
            early=np.stack(p,axis=1)
            inside.append(early);after.append(delta[:,1:].sum(-1)-early)
            mins.append(z['minutes'][:,1:]);neutral.append(air[1,:,0].sum(-1)*.25)
    return dates,h,sig,y,np.stack(inside,-1),np.stack(after,-1),np.stack(mins,-1),np.stack(neutral,-1)


def splits(values,indices):
    return np.stack([values[...,ix].mean(-1) for ix in indices],axis=-1)


def analyze(h,sig,y,early,later,minutes,neutral):
    groups=[prev.lowest(h,.25),prev.lowest(-h,.25),y.mean(-1)<0,y.mean(-1)>=0]
    diagnostic=[]
    for w in groups:
        stats=[(w*v.mean(-1)).sum()/w.sum() if w.sum() else np.nan for v in (early,later,early+later)]
        diagnostic.append([w.mean(),*stats])
    unseen=[tuple(i for i in range(8) if i not in part) for part in prev.HALVES]
    selection=splits(y,prev.HALVES)
    outcomes=[splits(v,unseen) for v in (early+later,y,minutes[:,:,0,:],minutes[:,:,1,:])]
    daily_base=neutral[:,1:].mean()
    nh_rank=rankdata(h,axis=0)
    blended=nh_rank[:,:,None,None]+rankdata(sig,axis=0)
    ref_rank=nh_rank[:,:,None]+rankdata(selection,axis=0)
    rows=[]
    for q in prev.BUDGETS:
        learned=prev.lowest(blended,q).mean(2)
        weights=[np.full_like(h,q)[:,:,None],prev.lowest(h,q)[:,:,None],
                 *[learned[:,:,i,None] for i in range(3)],
                 prev.lowest(selection,q),prev.lowest(outcomes[1],q),prev.lowest(ref_rank,q)]
        aggregate=np.array([[(w*v).sum(1).mean() for v in outcomes] for w in weights])
        air,nh,nh_min,do_min=aggregate.T
        target=air.min()
        retain=target/air if target>0 else np.full_like(air,np.nan)
        matched=air*retain
        pct=100*matched/daily_base
        n=nh*retain
        rows.append(np.column_stack([air,nh,retain,matched,pct,n,n[1]-n,n/pct,nh_min*retain,do_min*retain]))
    return np.array(rows),np.array(diagnostic)


def run(c):
    dates,*arrays=inputs(c)
    with np.load(prev.OUT/f'{c}.npz') as ref:
        values=ref['values'];blocks=ref['blocks']
        np.testing.assert_array_equal(ref['days'],dates)
    draws=[];diag=[]
    for rep,d in enumerate([np.arange(27),*blocks]):
        ix=(d[:,None]*5+np.arange(5)).ravel()
        v,g=analyze(*(a[ix] for a in arrays))
        np.testing.assert_allclose(v[:,:7,1],values[rep,:,:,0],atol=1e-12)
        draws.append(v);diag.append(g)
    temp=OUT/f'{c}_matched.part.npz'
    np.savez_compressed(temp,values=draws,diagnostics=diag,day=dates,blocks=blocks,methods=METHODS,metrics=METRICS)
    temp.replace(OUT/f'{c}_matched.npz')
    print(c,'400 paired estimates complete',flush=True)


def report():
    rows=[];groups=[]
    def interval(v):
        valid=v[1:][np.isfinite(v[1:])]
        bounds=np.quantile(valid,[.025,.975]) if len(valid) else [np.nan,np.nan]
        return [v[0],*bounds,len(valid)]
    for c in ('held','dev_raw'):
        with np.load(OUT/f'{c}_matched.npz') as z:
            val=z['values'];di=z['diagnostics']
        for i,q in enumerate(prev.BUDGETS):
            for j,m in enumerate(METHODS):
                for k,met in enumerate(METRICS):
                    rows.append([c,q,m,met,*interval(val[:,i,j,k])])
        for j,g in enumerate(GROUPS):
            for k,met in enumerate(DIAG):
                groups.append([c,g,met,*interval(di[:,j,k])])
        ratio=np.divide(di[:,0,3],di[:,1,3],out=np.full(len(di),np.nan),where=di[:,1,3]>0)
        groups.append([c,'low_over_high','net_ratio',*interval(ratio)])
    cols=['point','day_lo','day_hi','valid_blocks']
    tab=pd.DataFrame(rows,columns=['condition','budget','method','metric',*cols])
    tab.to_csv(HERE/'matched.csv',index=False)
    pd.DataFrame(groups,columns=['condition','group','metric',*cols]).to_csv(HERE/'diagnostics.csv',index=False)
    def gain(m):
        return tab.query("condition=='dev_raw' and method==@m and metric=='nh_gain'")
    cross=gain('cross_fit');feas=gain('nh4_F')
    full=(cross.valid_blocks==399).all() and np.isfinite(cross.point).all()
    v=dict(full_matching=bool(full),cross_met=bool(full and ((cross.point>=.03)&(cross.day_lo>0)).all()),
           cross_both_include_zero=bool(full and ((cross.day_lo<=0)&(cross.day_hi>=0)).all()),
           F_both_upper_below_001=bool(full and (feas.day_hi<.01).all()))
    (HERE/'verdict.json').write_text(json.dumps(v,indent=2)+'\n')
    print(v)


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    else:
        run(sys.argv[1])
