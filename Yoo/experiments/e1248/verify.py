"""Independent day-indexed LP and member-level evaluation of each saved allocation."""
import itertools
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from allocation import ARMS, HERE, ROOT, OUT, WORLDS


def independently_load(period, seed, days):
    worlds=[]
    for world in WORLDS:
        if period=='early':
            with np.load(ROOT/f'e1247/early_{world}_{seed}.npz') as z:
                v=z['values']
                order=list(zip(z['day'],z['member']))
        else:
            with np.load(ROOT/f'e1246/{world}_{seed}.npz') as z, np.load(ROOT/f'e1242/{world}_{seed}.npz') as ref:
                v=np.concatenate((ref['values'][:1],z['values']))
                order=list(zip(z['day'],z['member']))
                assert order==list(zip(ref['day'],ref['member']))
        assert order==list(itertools.product(days,range(5)))
        assert np.isfinite(v).all()
        air=v[...,0].mean(2)*23.75
        nh=15*(v[...,1]>4).sum(2)
        do=15*(v[...,2]>2).sum(2)
        changes=np.stack(((air-air[0])*100/air[0].mean(),nh-nh[0],do-do[0]),axis=-1)
        worlds.append(changes.reshape(10,len(days),5,3).transpose(1,0,2,3))
    return np.stack(worlds)


def optimum(change, groups):
    # One simplex per day. Days in the same information group share an allocation.
    m=change.mean(3)
    size=len(groups)*10
    costs=m.transpose(0,3,1,2).reshape(6,size)/len(groups)
    eq=[]
    rhs=[]
    for day in range(len(groups)):
        loc=np.arange(day*10,(day+1)*10)
        row=np.zeros(size+1)
        row[loc]=1
        eq.append(row)
        rhs.append(1)
        first=np.flatnonzero(groups==groups[day])[0]
        if first<day:
            for arm in range(9):
                row=np.zeros(size+1)
                row[loc[arm]]=1
                row[first*10+arm]=-1
                eq.append(row)
                rhs.append(0)
    lp=linprog(np.r_[np.zeros(size),-1.],A_ub=np.column_stack((costs,[1,0,0]*2)),b_ub=np.zeros(6),
               A_eq=eq,b_eq=rhs,bounds=[(0,1)]*size+[(None,None)],method='highs-ipm')
    assert lp.success
    return -lp.fun


def main():
    data=pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    ctx=pd.read_csv(OUT/'context.csv')
    train=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    assert list(ctx.day)==train[148:161]+train[168:188]
    data=data.loc[data.index.strftime('%Y-%m-%d').isin(ctx.day)]
    first=data.groupby(data.index.strftime('%Y-%m-%d')).apply(lambda rows: rows.nh4.loc[rows.index.min()])
    np.testing.assert_allclose(first.loc[ctx.day],ctx.first_nh)
    cutoff=np.median(first.loc[ctx.day[:16]])
    np.testing.assert_allclose(ctx.cutoff,cutoff)
    np.testing.assert_equal(ctx.high.to_numpy(),(first.loc[ctx.day]>cutoff).astype(int).to_numpy())
    weights=pd.read_csv(OUT/'weights.csv').set_index(['seed','method','group','arm'])
    scores=pd.read_csv(OUT/'scores.csv').set_index(['seed','method','period','world'])
    source=pd.read_csv(HERE.parent/'e1247/scores.csv').query("source=='oracle' and method=='mixed' and period=='late'").groupby('seed').saving_pct.min()
    assert len(weights)==1840 and len(scores)==112
    for seed in range(8):
        for period,ctx_rows in [('early',ctx.iloc[:16]),('late',ctx.iloc[16:])]:
            days=list(ctx_rows.day)
            raw=independently_load(period,seed,days)
            oracle=[]
            methods=['fixed','morning'] if period=='early' else ['fixed','morning','oracle_fixed','oracle_morning','oracle_day']
            for name in methods:
                if 'morning' in name:
                    group=ctx_rows.high.to_numpy()
                    n=2
                elif name=='oracle_day':
                    group=np.arange(len(days))
                    n=len(days)
                else:
                    group=np.zeros(len(days),int)
                    n=1
                w=np.array([[weights.loc[(seed,name,i,arm),'weight'] for arm in ARMS] for i in range(n)])
                np.testing.assert_allclose(w.sum(1),1,atol=1e-8)
                assert w.min()>=-1e-10
                level=np.array([np.average((raw[k]*w[group,:,None,None]).sum(1),axis=(0,1)) for k in range(2)])
                for world,(air,nh,do) in zip(WORLDS,level):
                    row=scores.loc[seed,name,period,world]
                    np.testing.assert_allclose(row.iloc[:3].astype(float),[-air,nh,do],atol=1e-8)
                    assert row.success==(-air>=1-1e-8 and max(nh,do)<=1e-8)
                if period=='early' or name.startswith('oracle'):
                    best=optimum(raw,group)
                    np.testing.assert_allclose(-level[:,0].max(),best,atol=1e-7)
                    assert level[:,1:].max()<=1e-8
                    if period=='late':
                        oracle.append(best)
            if period=='late':
                assert np.all(np.diff(oracle)>=-1e-8)
                np.testing.assert_allclose(source.loc[seed],oracle[0],atol=1e-8)
        print('verified',seed,flush=True)
    print('Verified 40 LP optima, 112 model scores, 1840 weights, morning observations, and archived fixed-policy bounds.')


if __name__=='__main__':
    main()
