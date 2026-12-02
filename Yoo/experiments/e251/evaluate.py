"""Select a reference on 81 dates and evaluate final greedy policies on later dates."""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linprog

# Earlier experiments import their own module named train.
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("e251_categorical", Path(__file__).with_name("train.py"))
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)
HERE, OUT, base, new, p, rules, tag = trial.HERE, trial.OUT, trial.base, trial.new, trial.p, trial.rules, trial.tag


def training_bank():
    rows=[]
    for g in range(16):
        with np.load(rules.OUT/f'train_{g}.npz') as z:
            assert list(z['codes'])==rules.CODES[4*g:4*g+4]
            rows.extend(z['metrics'].reshape(4,108,4,4)[:,:81].reshape(4,324,4))
    return np.stack(rows)


def reference():
    m=training_bank()
    neutral=m[rules.CODES.index('111')]
    nh=(m[:,:,1]-neutral[:,1]).mean(1)
    saved=(neutral[:,0]-m[:,:,0]).mean(1)
    best=rules.CODES[np.where(nh<=.05,saved,-np.inf).argmax()]
    fit=linprog(-saved,A_ub=[nh],b_ub=[.05],A_eq=[np.ones(64)],b_eq=[1])
    assert fit.success and np.isclose(fit.x.sum(),1)
    mix={c:float(w) for c,w in zip(rules.CODES,fit.x) if w>1e-9}
    record=dict(code=best,mix=mix,mix_nh=float(fit.x@nh),mix_saved_m3=float(fit.x@saved))
    OUT.mkdir(exist_ok=True)
    path=OUT/'reference.json'
    if path.exists():
        assert json.loads(path.read_text())==record
    path.write_text(json.dumps(record,indent=2)+'\n')
    print(record)


def final_codes():
    codes=[]
    for seed in range(16):
        with np.load(OUT/f'seed{seed}/complete.npz') as z:
            code=str(z['codes'][-1])
        agent=new(seed)
        agent.load(OUT/f'seed{seed}/last')
        assert tag(agent)[0]==code
        codes.append(code)
    return codes


def evaluate(condition,draw):
    world='refit' if condition=='dev_refit' else 'raw'
    tr,dev,env,floor=base.world(world)
    held=condition=='held'
    days=tr[81:] if held else dev
    noise=p.timing.block_noise(draw,108 if held else 34)
    noise=noise[81:] if held else noise
    ref=json.loads((OUT/'reference.json').read_text())
    codes=sorted(set(final_codes())|{ref['code'],'111'}|set(ref['mix']))
    eps=[(day,m) for day in days for m in range(5)]
    env.reset(eps*len(codes))
    n=len(eps)
    policy=np.repeat([[int(a) for a in c] for c in codes],n,axis=0)
    noise=np.tile(noise.repeat(5,axis=0),(len(codes),1))
    model=joblib.load(base.ROOT/'e225/feedback.joblib')
    h=[]
    for t in range(95):
        if t<84 and t%12==0:
            group=np.where(env.state[:,0]<=.3,0,1 if t==0 else 2)
            act=policy[np.arange(len(policy)),group]
        scale=p.LEVELS[act,int(t%12>=6)]+noise[:,t//12] if t<84 else 1.
        _,trace=p.advance(env,model,scale,floor)
        h.append(trace)
    m=base.metrics(np.stack(h,axis=1)).reshape(len(codes),n,4)
    with np.load(p.timing.OUT/f"{world}_{'train' if held else 'dev'}_0_0.npz") as z:
        correct=z['metrics'][rules.DRAWS.index(draw),-n:]
        np.testing.assert_array_equal(z['day'][-n:], [d for d,_ in eps])
        np.testing.assert_allclose(m[codes.index('111')],correct,rtol=0,atol=1e-7)
    if not held:
        with np.load(rules.OUT/f'{world}_dev_{draw}.npz') as z:
            for code in set(codes)&set(z['codes']):
                np.testing.assert_allclose(m[codes.index(code)],z['metrics'][list(z['codes']).index(code)],atol=1e-7,rtol=0)
    path=OUT/f'{condition}_{draw}.npz'
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,day=[d for d,_ in eps],member=[m for _,m in eps],codes=codes,metrics=m)
    tmp.replace(path)
    print(path.name,flush=True)


def report():
    ref=json.loads((OUT/'reference.json').read_text())
    labels=final_codes()
    bank=training_bank()
    on_fit=rules.relative(bank,bank[rules.CODES.index('111')]).mean(1)
    rows=[]
    selections=[]
    for seed,code in enumerate(labels):
        with np.load(OUT/f'seed{seed}/complete.npz') as z:
            assert z['log'].shape==(240,4) and z['samples'].shape==(240,32) and np.isfinite(z['log']).all()
            trajectory=z['codes']; probability=z['probability'][-1]
            selections.append(dict(seed=seed,code=code,last20_sampled_nh=z['log'][-20:,0].mean(),
                    fit_greedy_nh=on_fit[rules.CODES.index(code),1],fit_greedy_save=on_fit[rules.CODES.index(code),0],
                    min_mode_prob=probability.max(1).min(),checkpoints=' '.join(trajectory)))
    for cond in ['held','dev_raw','dev_refit']:
        draws=[]
        for draw in rules.DRAWS[1:]:
            with np.load(OUT/f'{cond}_{draw}.npz') as z:
                code_list=list(z['codes'])
                m=z['metrics']
                draws.append(rules.relative(m,m[code_list.index('111')]))
        by_member=np.mean(draws,axis=0).reshape(len(code_list),-1,5,4).mean(1)
        means=by_member.mean(1)
        threshold=.9*means[code_list.index(ref['code']),0]
        models=[('policy',seed,c,means[code_list.index(c)]) for seed,c in enumerate(labels)]
        models.extend([('reference',-1,ref['code'],means[code_list.index(ref['code'])]),
                       ('day_mix',-1,'mix',sum(w*means[code_list.index(c)] for c,w in ref['mix'].items()))])
        for role,seed,code,v in models:
            rows.append(dict(condition=cond,role=role,seed=seed,code=code,**dict(zip(rules.COLS,v)),
                             reference90=threshold,reach=bool(v[0]>=threshold and v[1]<=.05),
                             physical=bool(rules.physical(v))))
    scores=pd.DataFrame(rows)
    pd.DataFrame(selections).to_csv(HERE/'policies.csv',index=False)
    scores.to_csv(HERE/'scores.csv',index=False)
    print(scores.groupby(['condition','role'])[['reach','physical']].sum())
    print(pd.Series(labels).value_counts())


if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='reference':
        reference()
    elif cmd=='jobs':
        for condition in ('held','dev_raw','dev_refit'):
            for draw in rules.DRAWS[1:]:
                print(condition,draw)
    elif cmd=='eval':
        evaluate(args[0],int(args[1]))
    elif cmd=='report':
        report()
