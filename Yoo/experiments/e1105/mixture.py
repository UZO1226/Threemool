"""Fit day-level policy mixture probabilities on earlier dates and transfer them."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = ROOT/'e1105'
DRAWS = np.arange(24401, 24409)
ARMS = ('full', 'frozen')
MODES = ('original', 'rank')
COLS = ('air', 'nh', 'nh_min', 'do_min')


def load_daily(split):
    with np.load(ROOT/'e1103/A_0.npz') as source:
        days = source['day'][:27] if split == 'held' else source['day'][27:]
    rules_by_draw = []
    bank_dir = OUT if split == 'dev_refit' else ROOT/'e1093'
    for draw in DRAWS:
        with np.load(bank_dir/f'bank_{split}_{draw}.npz') as z:
            ref_days, members = z['day'], z['member']
            all_days = ref_days[::5]
            np.testing.assert_array_equal(ref_days, np.repeat(all_days,5))
            np.testing.assert_array_equal(members, np.tile(np.arange(5),len(all_days)))
            ix = np.array([list(all_days).index(d) for d in days])
            assert len(np.unique(ix)) == 27
            def daily(v):
                return v.reshape(-1,len(all_days),5,4)[:,ix].mean(axis=2)
            bank = dict(zip(z['codes'], daily(z['metrics'])))
        assert len(bank) == 64
        for exp in ['e1096','e1097']:
            with np.load(ROOT/exp/f'{split}_{draw}.npz') as z:
                np.testing.assert_array_equal(z['day'],ref_days)
                np.testing.assert_array_equal(z['member'],members)
                assert z['draw']==draw
                labels = list(z['names']) if exp=='e1096' else [f't{v:g}' for v in z['theta']]
                for name, data in zip(labels, daily(z['metrics'])):
                    if name.startswith('t'):
                        t = float(name[1:])
                        name = '002' if t == .3 else f't{t:g}'
                    if name in bank:
                        np.testing.assert_allclose(bank[name],data,atol=1e-7,rtol=0)
                    else:
                        bank[name] = data
        if not rules_by_draw:
            names = sorted(bank)
        assert names == sorted(bank)
        rules_by_draw.append(np.stack([bank[n] for n in names]))
    rule_days = np.mean(rules_by_draw,axis=0)
    controllers = {}
    for arm in ARMS:
        rows = []
        for s in range(16):
            with np.load(ROOT/f'e1094/seed{s}/{split}.npz') as z:
                np.testing.assert_array_equal(z['day'],ref_days)
                np.testing.assert_array_equal(z['member'],members)
                np.testing.assert_array_equal(z['draws'],DRAWS)
                ids = [np.flatnonzero((z['policy']==f'thirteen_{arm}') & (z['mode']==m)).item()
                       for m in MODES]
                rows.append(daily(z['metrics'][:,ids].mean(axis=0)))
        controllers[arm] = np.stack(rows)
    assert len(names)==74 and np.isfinite(rule_days).all()
    assert all(np.isfinite(v).all() for v in controllers.values())
    return days,names,rule_days,controllers


def solve(values, limits):
    # Subtract the benchmark to improve the conditioning of the objectives.
    diffs = values-limits
    res = linprog(diffs[:,0], A_ub=diffs[:,1:].T, b_ub=np.zeros(3),
                  A_eq=np.ones((1,len(values))), b_eq=[1.], bounds=(0,None),method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    w = res.x
    assert np.min(w)>=-1e-10 and abs(w.sum()-1)<1e-8
    assert (w@diffs[:,1:] <= 1e-7).all()
    return w


def select():
    # Known synthetic optimum requires both extreme policies.
    toy = np.array([[0,2,0,0],[4,0,0,0],[3,1,0,0]],dtype=float)
    np.testing.assert_allclose(solve(toy,toy[2]),[.5,.5,0.],atol=1e-8)
    days,names,rules,pol = load_daily('held')
    base = rules.mean(axis=1)
    limit = base[names.index('002')]
    baseline = solve(base,limit)
    weights = []
    for arm in ARMS:
        arm_weights = []
        for seed in range(16):
            m = np.concatenate([base,pol[arm][seed].mean(axis=1)])
            w = solve(m,limit)
            saving = baseline@base[:,0] - w@m[:,0]
            assert saving >= -1e-6
            if saving <= 1e-6:
                w = np.r_[baseline,0.,0.]
            arm_weights.append(w)
        weights.append(arm_weights)
    OUT.mkdir(exist_ok=True)
    target = OUT/'selection.npz'
    payload = dict(weights=weights, baseline=baseline, names=names, days=days, arms=ARMS)
    if target.exists():
        with np.load(target) as old:
            for k,v in payload.items():
                np.testing.assert_array_equal(old[k],v)
    else:
        tmp=target.with_suffix('.part.npz')
        np.savez_compressed(tmp,**payload)
        tmp.replace(target)
    print('Weights fixed from held dates for 32 checkpoint pairs of execution modes.', flush=True)


def compare(candidate,reference,idx):
    # Both arrays have axes policy seed, date, metric.
    delta = candidate-reference
    avg = delta.mean(axis=1)
    base_air = reference.mean(axis=1)[:,0]
    saving = -100*avg[:,0]/base_air
    passed = (saving>=.25) & (avg[:,1:] <= 1e-8).all(axis=1)
    daily = delta.mean(axis=0)
    samples = daily[idx].mean(axis=1)
    summary = dict(passes=int(passed.sum()), saving_pct=float(saving.mean()))
    for j,name in enumerate(COLS):
        lo,hi = np.percentile(samples[:,j],[2.5,97.5])
        summary.update({name:daily[:,j].mean(), name+'_lo':lo, name+'_hi':hi})
    return summary,passed,avg,saving


def evaluate():
    with np.load(OUT/'selection.npz') as z:
        w,baseline,names,earlier = z['weights'],z['baseline'],list(z['names']),z['days']
        np.testing.assert_array_equal(z['arms'],ARMS)
    rng = np.random.default_rng(1105)
    idx = ((rng.integers(27,size=(10000,7,1))+np.arange(4))%27).reshape(10000,-1)[:,:27]
    summaries,details,selected = [],[],[]
    for arm,ws in zip(ARMS,w):
        for seed,weights in enumerate(ws):
            for label,v in zip(names+list(MODES),weights):
                if v>0:selected.append(dict(arm=arm,seed=seed,policy=label,probability=v))
    for label,v in zip(names,baseline):
        if v>0:selected.append(dict(arm='rules',seed=-1,policy=label,probability=v))
    for split in ['held','dev_raw','dev_refit']:
        days,labels,rd,pdct = load_daily(split)
        assert names==labels
        if split=='held':np.testing.assert_array_equal(days,earlier)
        else:assert not set(earlier)&set(days)
        rules = np.einsum('k,kdm->dm',baseline,rd)
        only = rd[names.index('002')]
        mixtures = {}
        for arm,ws in zip(ARMS,w):
            mixtures[arm] = np.einsum('sk,kdm->sdm',ws[:,:-2],rd) + np.einsum('sk,skdm->sdm',ws[:,-2:],pdct[arm])
        target = OUT/f'daily_{split}.npz'
        np.savez_compressed(target,day=days,rule=rules,rule002=only,**mixtures)
        for arm,ref in [('full','rules'),('frozen','rules'),('full','frozen'),('full','002'),('frozen','002'),('rules','002')]:
            candidates = {**mixtures,'rules':np.broadcast_to(rules,(16,27,4)),
                          '002':np.broadcast_to(only,(16,27,4))}
            summary,passed,means,saving = compare(candidates[arm],candidates[ref],idx)
            # The deterministic rule mixture has one controller across all seeds.
            if arm=='rules':summary['passes']=int(passed[0])
            summaries.append(dict(split=split,arm=arm,reference=ref,**summary))
            for s in range(1 if arm=='rules' else 16):
                details.append(dict(split=split,arm=arm,reference=ref,seed=s,passes=passed[s],
                                    saving_pct=saving[s],**dict(zip(COLS,means[s]))))
    scores=pd.DataFrame(details)
    scores.to_csv(HERE/'seed_scores.csv',index=False)
    pd.DataFrame(summaries).to_csv(HERE/'contrasts.csv',index=False)
    pd.DataFrame(selected).to_csv(HERE/'weights.csv',index=False)
    verdict={}
    for ref in ['rules','frozen','002']:
        sub=scores.query("arm=='full' and reference==@ref and split!='held'")
        paired=sub.pivot(index='seed',columns='split',values='passes')
        verdict[ref]=dict(each=paired.sum().astype(int).to_dict(),both=int(paired.all(axis=1).sum()),
                          passes=bool((paired.sum()>=12).all()))
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':
    {'select':select,'evaluate':evaluate}[sys.argv[1]]()
