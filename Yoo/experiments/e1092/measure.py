"""Evaluate the actual greedy rules and the archived e252 policies."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from category_train import T, ROOT, HERE, OUT, ARMS, evaluation, encode, rule, category_rollout

CONDITIONS = ('held','dev_raw','dev_refit')
METRICS = list(T.rules.COLS)


def decode():
    table=[]
    for seed in range(16):
        d=OUT/f'seed{seed}'
        with np.load(d/'complete.npz') as z, np.load(T.OUT/f'seed{seed}/complete.npz') as prev:
            np.testing.assert_array_equal(z['samples'],prev['samples'])
            for i,arm in enumerate(ARMS):
                a=T.new(arm,seed)
                a.load(d/arm/'240')
                c=rule(a)
                assert c==z['codes'][-1,i]
                table.append(dict(seed=seed,arm=arm,code=c))
    (OUT/'policy_codes.json').write_text(json.dumps(table,indent=2)+'\n')


def bank(cond,draw):
    dest=OUT/f'{cond}_{draw}.npz'
    if dest.exists():
        return
    tr,dev,env,floor=T.base.world('refit' if cond=='dev_refit' else 'raw')
    evaluation.reuse_identical_predictions(env)
    days=tr[81:] if cond=='held' else dev
    eps=[(d,m) for d in days for m in range(5)]
    metadata=json.loads((OUT/'policy_codes.json').read_text())
    codes=sorted({'002','111'} | {p['code'] for p in metadata})
    tables=np.repeat([[int(a) for a in c] for c in codes],len(eps),axis=0)
    noise=T.p.timing.block_noise(draw,len(tr) if cond=='held' else len(dev))[-len(days):].repeat(5,axis=0)
    common=np.tile(noise,(len(codes),1))
    model=joblib.load(ROOT/'e225/feedback.joblib')
    env.reset(eps*len(codes))
    trace=[]
    for t in range(95):
        if t<84 and t%12==0:
            cat=np.where(env.state[:,0]<=.3,0,1 if t==0 else 2)
            np.testing.assert_array_equal(cat,encode(env.obs(),t==0).argmax(1))
            action=tables[np.arange(len(cat)),cat]
        scale=T.p.LEVELS[action,int(t%12>=6)]+common[:,t//12] if t<84 else 1.
        trace.append(T.p.advance(env,model,scale,floor)[1])
    m=T.base.metrics(np.stack(trace,1)).reshape(len(codes),len(eps),4)
    with np.load(ROOT/f'e251/{cond}_{draw}.npz') as z:
        np.testing.assert_array_equal(z['day'],np.repeat(days,5))
        np.testing.assert_array_equal(z['member'],np.tile(np.arange(5),len(days)))
        for c in set(z['codes']) & set(codes):
            np.testing.assert_allclose(m[codes.index(c)],z['metrics'][list(z['codes']).index(c)],rtol=0,atol=1e-7)
    if draw==evaluation.DRAWS[0]:
        agents=[T.new(a,0) for a in ARMS]
        for a,name in zip(agents,ARMS):a.load(OUT/'seed0'/name/'240')
        _, histories=category_rollout(agents,env,model,floor,eps,None,[False]*2,noise=noise)
        for a,h in zip(agents,histories):
            np.testing.assert_allclose(T.base.metrics(h),m[codes.index(rule(a))],rtol=0,atol=1e-7)
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,codes=codes,day=np.repeat(days,5),member=np.tile(np.arange(5),len(days)),metrics=m)
    tmp.replace(dest)


def scores(cond):
    meta=json.loads((OUT/'policy_codes.json').read_text())
    rows=[]
    for seed in range(16):
        with np.load(T.OUT/f'seed{seed}/{cond}.npz') as old:
            np.testing.assert_array_equal(old['draws'],evaluation.DRAWS)
            for arm in ARMS:
                ix=np.flatnonzero((old['arm']==arm)&(old['mode']=='greedy')&(old['update']==240)).item()
                code=next(p['code'] for p in meta if p['seed']==seed and p['arm']==arm)
                values={'coarse':[],'sensors':[]}
                for j,draw in enumerate(evaluation.DRAWS):
                    with np.load(OUT/f'{cond}_{draw}.npz') as z:
                        for k in ('day','member'):np.testing.assert_array_equal(old[k],z[k])
                        names=list(z['codes'])
                        ref=z['metrics'][names.index('111')]
                        for key,mat in [('coarse',z['metrics'][names.index(code)]),('sensors',old['metrics'][j,ix])]:
                            values[key].append(T.rules.relative(mat,ref))
                for key,v in values.items():
                    avg=np.mean(v,axis=(0,1))
                    rows.append(dict(split=cond,seed=seed,arm=arm,inputs=key,
                                     code=code if key=='coarse' else None,
                                     **dict(zip(METRICS,avg)),passed=bool(T.rules.physical(avg))))
    pd.DataFrame(rows).to_csv(OUT/f'scores_{cond}.csv',index=False)


def report():
    table=pd.concat([pd.read_csv(OUT/f'scores_{c}.csv',dtype={'code':str}) for c in CONDITIONS])
    table.to_csv(HERE/'scores.csv',index=False)
    summary=table.groupby(['split','inputs','arm']).agg(**{k:(k,'mean') for k in METRICS},passes=('passed','sum'))
    summary.to_csv(HERE/'summary.csv')
    idx=np.random.default_rng(345).integers(16,size=(10000,16))
    comparisons=[]
    for cond,g in table.groupby('split'):
        pairs=[('inputs','coarse','frozen','sensors','frozen'),
               ('representation','coarse','full','coarse','frozen'),
               ('sensor_representation','sensors','full','sensors','frozen')]
        for label,ai,aa,bi,ba in pairs:
            left=g[(g.inputs==ai)&(g.arm==aa)].set_index('seed').sort_index()
            right=g[(g.inputs==bi)&(g.arm==ba)].set_index('seed').sort_index()
            assert len(left)==len(right)==16
            for k in METRICS+['passed']:
                diff=(left[k].astype(float)-right[k].astype(float)).to_numpy()
                lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
                comparisons.append(dict(split=cond,comparison=label,metric=k,mean=diff.mean(),lo=lo,hi=hi))
    contrasts=pd.DataFrame(comparisons)
    contrasts.to_csv(HERE/'contrasts.csv',index=False)
    main=['held','dev_raw']
    minimum=all(summary.loc[(c,'coarse','frozen'),'passes']>=8 for c in main)
    def gains(label):
        return contrasts[(contrasts.comparison==label) & (contrasts.metric=="passed")
                         & contrasts.split.isin(main)]
    improvement=gains('inputs')
    learned=gains('representation')
    return dict(positive_control=bool(minimum),
                input_gain=bool(minimum and (improvement['mean']>=.25).all()),
                representation_gain=bool((learned['mean']>=.25).all() and (learned.lo>0).all()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['decode','bank','scores','report'])
    parser.add_argument('split',nargs='?',choices=CONDITIONS)
    parser.add_argument('draw',nargs='?',type=int)
    args=parser.parse_args()
    if args.task=='decode':decode()
    elif args.task=='bank':bank(args.split,args.draw)
    elif args.task=='scores':scores(args.split)
    else:(HERE/'verdict.json').write_text(json.dumps(report(),indent=2)+'\n')
