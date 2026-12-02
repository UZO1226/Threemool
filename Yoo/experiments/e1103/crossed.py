"""Fixed-budget reciprocal surrogate fits, evaluated on archived categorical policies."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1092'))
from category_train import T, ROOT, evaluation, rule

OUT = ROOT/'e1103'
SEEDS = [0,198,1,2,3,4,5,6]
DRAWS = np.arange(24401,24409)
SELECT = np.linspace(0,33,27).astype(int)
PREP = ROOT/'e139/main/prefix108/prepared'


def policy_bank():
    policies=json.loads((ROOT/'e1092/policy_codes.json').read_text())
    assert {(p['arm'],p['seed']) for p in policies}=={(a,s) for a in ('full','frozen') for s in range(16)}
    for row in policies:
        agent=T.new(row['arm'],row['seed'])
        agent.load(ROOT/f"e1092/seed{row['seed']}"/row['arm']/'240')
        assert rule(agent)==row['code']
    (OUT/'policies.json').write_text(json.dumps(policies,indent=2)+'\n')


def fit_path(variant,seed,days):
    if variant=='A' and seed in [0,198]:
        src=PREP if seed==0 else ROOT/'e198/prefix108'
        return src/'surrogate.pkl'
    folder=OUT/f'{variant}_{seed}'
    folder.mkdir(exist_ok=True)
    path=folder/'surrogate.pkl'
    if not path.exists():
        dataset=pd.read_pickle(PREP/'data.pkl')
        train=pd.concat([dataset['data'].loc[day] for day in days])
        assert len(days)==108 and len(train)==96*108
        trainer=T.base.f.park.choices.folds.train_gbm
        temp=folder/'fit.part.pkl'
        trainer(train,dict(train=days,val=days[-22:]),temp,seed=seed)
        temp.replace(path)
    return path


def simulate(env,feedback,floor,days,noise,codes):
    pairs=[(d,m) for d in days for m in range(5)]
    env.reset(pairs*len(codes))
    count=len(pairs)
    tables=np.repeat([[int(a) for a in (code if code!='wide' else '002')] for code in codes],count,axis=0)
    cutoff=np.repeat([.6 if c=='wide' else .3 for c in codes],count)
    jitter=np.tile(noise.repeat(5,axis=0),(len(codes),1))
    trace=[]
    for t in range(95):
        if t<84 and t%12==0:
            category=np.where(env.state[:,0]<=cutoff,0,1 if t==0 else 2)
            act=tables[np.arange(len(tables)),category]
        scale=T.p.LEVELS[act,int(t%12>=6)]+jitter[:,t//12] if t<84 else 1.
        trace.append(T.p.advance(env,feedback,scale,floor)[1])
    return T.base.metrics(np.stack(trace,axis=1)).reshape(len(codes),len(days),5,4)


def verify_archive(seed,draw,codes,metric,left_ids,right_ids):
    for split,take,ids in [('held',slice(0,len(left_ids)),left_ids),
                           ('dev_raw' if seed==0 else 'dev_refit',slice(len(left_ids),None),right_ids)]:
        if split=='held' and seed==198:continue
        with np.load(ROOT/f'e1096/{split}_{draw}.npz') as z:
            for code,label in [('wide','t0.6'),('002','t0.3'),('111','111')]:
                other=z['metrics'][list(z['names']).index(label)].reshape(-1,5,4)
                np.testing.assert_allclose(metric[codes.index(code),take],other[ids],atol=1e-7,rtol=0)
        with np.load(ROOT/f'e1092/{split}_{draw}.npz') as z:
            for code in set(z['codes'])&set(codes):
                other=z['metrics'][list(z['codes']).index(code)].reshape(-1,5,4)
                np.testing.assert_allclose(metric[codes.index(code),take],other[ids],atol=1e-7,rtol=0)


def run(variant,seed,smoke):
    OUT.mkdir(exist_ok=True)
    if smoke:policy_bank()
    dest=OUT/f'{variant}_{seed}.npz'
    if dest.exists() and not smoke:
        with np.load(dest) as z:assert z['metrics'].shape[:1]==(len(DRAWS),)
        return
    tr,dev,env,floor=T.base.world('raw')
    left=list(tr[81:]);right=[dev[i] for i in SELECT]
    train=list(tr[:81])+(left if variant=='A' else right)
    assert len(train)==len(set(train))==108 and len(set(left)&set(right))==0
    path=fit_path(variant,seed,train)
    env.dyn=type(env.dyn)(path)
    evaluation.reuse_identical_predictions(env)
    feedback=joblib.load(ROOT/'e225/feedback.joblib')
    policies=json.loads((OUT/'policies.json').read_text())
    codes=sorted({'wide','111','002'}|{p['code'] for p in policies})
    if smoke:left,right=left[:1],right[:1]
    days=left+right
    draws=DRAWS[:1] if smoke else DRAWS
    metrics=[]
    for draw in draws:
        noise=np.concatenate([T.p.timing.block_noise(draw,len(tr))[81:81+len(left)],
                              T.p.timing.block_noise(draw,len(dev))[SELECT[:len(right)]]])
        values=simulate(env,feedback,floor,days,noise,codes)
        assert np.isfinite(values).all()
        if variant=='A' and seed in [0,198]:
            verify_archive(seed,draw,codes,values,np.arange(len(left)),SELECT[:len(right)])
        metrics.append(values)
        print(variant, seed, int(draw), "verified draw", flush=True)
    if not smoke:
        tmp=dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,metrics=metrics,codes=codes,day=days,train=train,draw=draws,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        tmp.replace(dest)
    print(variant,seed,len(days),len(draws),'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variant',choices=['A','B']);p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    run(a.variant,a.seed,a.smoke)
