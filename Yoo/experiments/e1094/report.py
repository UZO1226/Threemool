"""Summarize all seeds before assessing the registered five-input comparisons."""
import json
import numpy as np
import pandas as pd
from evaluate_actions import CONDITIONS, HERE, MODES, OUT, POLICIES, SPECS, T, evaluation

COLS=list(T.rules.COLS)


def seed_scores(cond,seed):
    rows=[]
    with np.load(OUT/f'seed{seed}/{cond}.npz') as z:
        np.testing.assert_array_equal(z['draws'],evaluation.DRAWS)
        assert list(zip(z['policy'],z['mode']))==SPECS
        pairs=[evaluation.reference(cond,d,z['day'][::5]) for d in z['draws']]
        neutral,rule002=(np.stack(x) for x in zip(*pairs))
        data=z['metrics']
        decisions=z['decisions']
        for i,(p,m) in enumerate(SPECS+[('rule','002')]):
            vals=(rule002 if p=='rule' else data[:,i])
            means=T.rules.relative(vals,neutral).mean((0,1))
            row=dict(split=cond,seed=seed,policy=p,mode=m,**dict(zip(COLS,means)),
                     passed=bool(T.rules.physical(means)),air=vals[...,0].mean())
            if p!='rule':
                proposed,allowed,executed,eligible=np.moveaxis(decisions[:,i],-1,0)
                mask=eligible.astype(bool)
                row.update(eligible_pct=100*mask.mean(),changed_pct=100*(proposed!=executed).mean(),
                           eligible_cut_pct=100*(executed[mask]==0).mean())
                for a in range(4):row[f'eligible_action{a}_pct']=100*(executed[mask]==a).mean()
            rows.append(row)
    return rows


def summarize():
    table=pd.DataFrame([row for c in CONDITIONS for s in range(16) for row in seed_scores(c,s)])
    assert len(table)==624 and not table.duplicated(['split','policy','mode','seed']).any()
    table.to_csv(HERE/'scores.csv',index=False)
    measures=COLS+['air','eligible_pct','changed_pct','eligible_cut_pct']+[f'eligible_action{a}_pct' for a in range(4)]
    summary=table.groupby(['split','policy','mode']).agg(**{k:(k,'mean') for k in measures},passes=('passed','sum'))
    summary.to_csv(HERE/'summary.csv')
    sampling=np.random.default_rng(1094).integers(16,size=(10000,16))
    records=[]
    for (c,p),g in table[table.policy!='rule'].groupby(['split','policy']):
        comp={m:gg.set_index('seed').sort_index() for m,gg in g.groupby('mode')}
        comp['002']=table.loc[(table.split==c)&(table.policy=='rule')].set_index('seed').sort_index()
        for a,b in [('rank','force2'),('rank','replace0'),('rank','002'),('replace0','force2'),('force2','original')]:
            for metric in COLS+['passed']:
                d=(comp[a][metric].astype(float)-comp[b][metric].astype(float)).to_numpy()
                lo,hi=np.quantile(d[sampling].mean(1),[.025,.975])
                records.append(dict(split=c,policy=p,arm=a,control=b,metric=metric,mean=d.mean(),lo=lo,hi=hi))
    delta=pd.DataFrame(records).set_index(['split','policy','arm','control','metric'])
    delta.to_csv(HERE/'contrasts.csv')
    criteria=[]
    for c in ['dev_raw','dev_refit']:
        p='five_frozen'
        rank=summary.loc[c,p,'rank']
        for comp in ('force2','replace0'):
            v=delta.loc[(c,p,'rank',comp,'save_pct')]
            other=summary.loc[c,p,comp]
            ok=(rank.passes>=8 and rank.passes>=other.passes-2 and v['mean']>=.25 and v.lo>0)
            criteria.append(dict(split=c,comparison=comp,passed=bool(ok)))
        d=delta.xs((c,p,'rank','002'))
        criteria.append(dict(split=c,comparison='002',passed=bool(d.loc['save_pct','mean']>0 and
                        (d.loc[['nh','nh_min','do_min'],'mean']<=0).all())))
    result={k:all(v['passed'] for v in criteria if v['comparison']==k) for k in ('force2','replace0','002')}
    result['replicated_override']=bool(summary.loc['dev_raw','five_frozen','force2'].passes>=8)
    result['by_world']=criteria
    (HERE/'verdict.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    summarize()
