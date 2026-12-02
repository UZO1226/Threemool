"""Prespecified seed counts and equal-air comparison against episode mixtures."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from evaluate_five import CONDITIONS
from five_inputs import T, evaluation, HERE, ROOT, OUT, UPDATES

COLS=T.rules.COLS


def envelope(bank,air):
    x,y=bank[:,0],bank[:,1]
    if not x.min()<=air<=x.max():
        return np.nan
    # Center and scale to keep the two equality constraints well conditioned.
    centered=(x-air)/max(float(np.ptp(x)),1.)
    fit=linprog(y,A_eq=np.stack([np.ones(len(x)),centered]),b_eq=[1.,0.],
                bounds=(0,None),method='highs')
    if not fit.success:
        raise RuntimeError(fit.message)
    np.testing.assert_allclose(fit.x@x,air,atol=1e-5,rtol=0)
    np.testing.assert_allclose(fit.x.sum(),1,atol=1e-8)
    return float(fit.fun)


def exact_times():
    by_draw=[]
    for draw in evaluation.DRAWS:
        with np.load(OUT/f'bank_dev_raw_{draw}.npz') as z:
            codes=list(z['codes'])
            m=z['metrics']
            by_draw.append(T.rules.relative(m,m[codes.index('111')]).mean(1))
    successes=T.rules.physical(np.mean(by_draw,axis=0))
    rows=[]
    for s in range(16):
        with np.load(ROOT/f'e1092/seed{s}/complete.npz') as z:
            for u in UPDATES:
                for a,c in zip(z['arm'],z['codes'][u//20-1]):
                    rows.append(dict(seed=s,arm=a,update=u,code=c,passed=bool(successes[codes.index(c)])))
    pd.DataFrame(rows).to_csv(HERE/'prior_checkpoints.csv',index=False)


def summarize():
    rows=[]
    for c in CONDITIONS:
        for s in range(16):
            with np.load(OUT/f'seed{s}/{c}.npz') as z, np.load(T.OUT/f'seed{s}/{c}.npz') as old:
                dates=z['day'][::5]
                neutral=np.stack([evaluation.reference(c,d,dates)[0] for d in evaluation.DRAWS])
                for k in ('day','member','draws'):np.testing.assert_array_equal(old[k],z[k])
                for arm,u,m in [('five',u,z['metrics'][:,j]) for j,u in enumerate(z['updates'])]+[
                        ('thirteen',240,old['metrics'][:,np.flatnonzero((old['arm']=='frozen')&
                            (old['mode']=='greedy')&(old['update']==240)).item()])]:
                    v=T.rules.relative(m,neutral).mean((0,1))
                    rows.append(dict(seed=s,split=c,arm=arm,update=u,**dict(zip(COLS,v)),passed=T.rules.physical(v)))
        coarse=pd.read_csv(HERE.parent/'e1092/scores.csv').query("inputs=='coarse' and arm=='frozen' and split==@c")
        assert len(coarse)==16
        for row in coarse.to_dict('records'):
            rows.append(dict(seed=row['seed'],split=c,arm='three',update=240,
                             **{k:row[k] for k in COLS+['passed']}))
    df=pd.DataFrame(rows)
    assert len(df)==288 and not df.duplicated(['arm','split','seed','update']).any()
    df.to_csv(HERE/'scores.csv',index=False)
    summary=df.groupby(['split','arm','update']).agg(**{k:(k,'mean') for k in COLS},passes=('passed','sum'))
    summary.to_csv(HERE/'summary.csv')
    five=summary.xs('five',level='arm').passes
    return dict(transfer_candidate=bool(min(five.loc['held'].min(),five.loc['dev_raw'].min())>=8),
                removal_insufficient=bool(five.loc['dev_raw'].max()<4))


def hull_comparison():
    tr,_,env,_=T.base.world('raw')
    groups=json.loads((ROOT/'e254/groups.json').read_text())
    cut=max(v for d,v in zip(groups['days'],groups['flow']) if d in groups['groups']['low'])
    days=tr[81:]
    low=[d for d in days if env.day_data[d]['exo'][:,0].mean()<=cut]
    mask=np.isin(np.repeat(days,5),low)
    records=[]
    for draw in evaluation.DRAWS:
        with np.load(OUT/f'bank_held_{draw}.npz') as z:
            np.testing.assert_array_equal(z['day'],np.repeat(days,5))
            np.testing.assert_array_equal(z['codes'],T.rules.CODES)
            records.append(z['metrics'][:,mask].mean(1))
    bank=np.mean(records,axis=0)
    pd.DataFrame(dict(code=T.rules.CODES,air=bank[:,0],nh=bank[:,1])).to_csv(HERE/'rule_bank.csv',index=False)
    rows=[]
    for s in range(16):
        with np.load(OUT/f'seed{s}/held.npz') as new,np.load(T.OUT/f'seed{s}/held.npz') as old:
            prev=np.flatnonzero((old['arm']=='frozen')&(old['mode']=='greedy')&(old['update']==240)).item()
            for name,z,j in [('five',new,list(new['updates']).index(240)),('thirteen',old,prev)]:
                met=z['metrics'][:,j][:,mask].mean((0,1))
                minimum=envelope(bank,met[0])
                rows.append(dict(seed=s,arm=name,air=met[0],nh=met[1],minimum_nh=minimum,gap=met[1]-minimum))
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/'matched_air.csv',index=False)
    paired=frame.pivot(index='seed',columns='arm',values='gap').dropna()
    d=(paired.five-paired.thirteen).to_numpy()
    interval=[None,None]
    if len(d)>=2:
        draws=np.random.default_rng(1093).integers(len(d),size=(10000,len(d)))
        interval=np.quantile(d[draws].mean(1),[.025,.975]).tolist()
    return dict(low_days=len(low),paired=len(d),gap_delta=float(d.mean()) if len(d) else None,
                interval=interval,lower_gap=bool(len(d)>=2 and d.mean()<=-.03 and interval[1]<0))


if __name__=='__main__':
    exact_times()
    result={**summarize(),**hull_comparison()}
    (HERE/'verdict.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
