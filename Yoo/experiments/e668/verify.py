"""Replay witnesses from raw plant paths and certify each excluded first command."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from admissible import HERE, ENDS, policy, cells, reached
from e652.repair_bounds import substitute


def physical(trace,end):
    flow,nh,do = np.moveaxis(trace[...,:end,:],-1,0)
    return np.stack((flow.sum(axis=-1)/4,15*(nh>4).sum(axis=-1),15*(do>2).sum(axis=-1),
                     nh.mean(axis=-1)),axis=-1)


def run(root):
    inputs = reached.logs()
    tests = pd.read_csv(HERE/"tests.csv").set_index(["seed","stage","day","member","parent"])
    work = pd.read_csv(HERE/"schedules.csv",dtype={"arms":str}).groupby(["seed","stage"])
    records = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","witness","world","end"])
    assert tests.index.is_unique and len(tests)==1800
    checked = 0
    for key,group in work:
        cases = cells(root,*key,inputs)
        day,member,code = cases[0][:3]
        rr = np.arange(len(day))
        t = np.where(code,15+6*((code-1)//3),2)
        amounts = []
        for case in cases:
            for end in ENDS:
                base = physical(case[5],end)
                delta = physical(case[6],end)-base
                delta[...,0] *= 100/base[:,0].mean()
                amounts.append(np.swapaxes(delta,0,1)/len(day))
        matrix = np.concatenate(amounts,axis=2)
        solutions = {}
        for rec in group.itertuples():
            actions = np.array([int(a,16) for a in rec.arms])
            solutions[rec.witness] = actions
            for world,case in zip(("raw","refit"),cases):
                for end in ENDS:
                    base = physical(case[5],end).mean(axis=0)
                    diff = physical(case[6][actions,rr],end).mean(axis=0)-base
                    saving = -100*diff[0]/base[0]
                    row = records.loc[(*key,rec.witness,world,end)]
                    np.testing.assert_allclose(row[policy.first.FIELDS+["saving"]].to_numpy(float),np.r_[diff,saving],atol=1e-8,rtol=0)
                    assert saving>=.5-1e-8 and (diff[1:]<=policy.LIMIT[1:]+1e-8).all()
        for i in rr:
            for p in range(3):
                rec = tests.loc[(*key,day[i],member[i],p)]
                for w,case in zip(("raw","refit"),cases):
                    delivered = case[6][4*p:4*p+4,i,t[i],0]
                    np.testing.assert_allclose(delivered,rec[w],atol=1e-9,rtol=0)
                if rec.possible:
                    assert solutions[rec.witness][i]//4==p
                else:
                    # Remove the tested row, then include one of its four continuations
                    # as a fixed contribution in each independent feasibility problem.
                    others = matrix[rr!=i]
                    for arm in range(4*p,4*p+4):
                        v = others.copy()
                        v[0] += matrix[i,arm]
                        assert substitute(v,np.zeros(v.shape[:2],bool)) is None
                checked += 1
    print(f"Verified {checked} first-command tests, {len(records)} physical endpoints.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
