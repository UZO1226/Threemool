"""Project the paired feasible schedules onto each individual first delivery."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e666"))
from first_tables import load, reached, solve, policy, ENDS


def cells(root,seed,stage,inputs):
    cases = [load(root,(seed,stage,w),inputs) for w in ("raw","refit")]
    for a,b in zip(cases[0][:3],cases[1][:3]):
        np.testing.assert_array_equal(a,b)
    return cases


def run(root,pilot):
    inputs = reached.logs()
    tests,schedules,metrics,rows = [],[],[],[]
    for seed in ([11] if pilot else range(10,15)):
        for stage in (("fit",) if pilot else ("fit","check")):
            cases = cells(root,seed,stage,inputs)
            days,member,code = cases[0][:3]
            n = len(days)
            r = np.arange(n)
            cost = np.concatenate([case[7] for case in cases],axis=2)
            limit = np.tile(policy.LIMIT,4)
            t = np.where(code,15+6*((code-1)//3),2)
            flows = np.stack([case[6][::4,r,t,0].T for case in cases],axis=2)
            available = np.ones((n,3),bool)
            hits = np.full((n,3),-1)
            saved = {}

            def witness(pick):
                key = tuple(pick)
                if key in saved:
                    return saved[key]
                idx = len(saved)
                saved[key] = idx
                tag = dict(seed=seed,stage=stage,witness=idx)
                schedules.append(tag|dict(arms="".join("0123456789ab"[a] for a in pick)))
                for world,case in zip(("raw","refit"),cases):
                    for end in ENDS:
                        base = policy.first.costs(case[5],end).mean(axis=0)
                        delta = policy.first.costs(case[6][pick,r],end).mean(axis=0)-base
                        saving = -100*delta[0]/base[0]
                        assert saving>=.5-1e-8 and (delta[1:]<=policy.LIMIT[1:]+1e-8).all()
                        metrics.append(tag|dict(world=world,end=end,saving=saving)|dict(zip(policy.first.FIELDS,delta)))
                hits[r,pick//4] = idx
                return idx

            first = solve(cost)
            assert first is not None
            witness(first)
            initial = cost[r,first].sum(axis=0)
            for i in r:
                for p in range(3):
                    if hits[i,p]>=0:
                        continue
                    ids = np.arange(4*p,4*p+4)
                    fits = np.flatnonzero((initial-cost[i,first[i]]+cost[i,ids]<=limit+1e-9).all(axis=1))
                    if len(fits):
                        pick = first.copy()
                        pick[i] = ids[fits[0]]
                    else:
                        # All other rows retain their complete menus. A repeated column
                        # simply expresses that the tested row has four continuations.
                        menu = np.tile(np.arange(12),(n,1))
                        menu[i] = np.tile(ids,3)
                        out = solve(cost[r[:,None],menu])
                        pick = menu[r,out] if out is not None else None
                    if pick is None:
                        available[i,p] = False
                    else:
                        assert pick[i]//4==p
                        witness(pick)
            np.testing.assert_array_equal(available,hits>=0)
            for i in r:
                field = dict(seed=seed,stage=stage,day=days[i],member=member[i],active=bool(code[i]))
                groups = {tuple(flow) for flow in flows[i]}
                allowed = {tuple(flow) for flow,ok in zip(flows[i],available[i]) if ok}
                assert allowed
                for p in range(3):
                    same = (flows[i]==flows[i,p]).all(axis=1)
                    assert (available[i,same]==available[i,p]).all()
                    tests.append(field|dict(parent=p,raw=flows[i,p,0],refit=flows[i,p,1],
                                            possible=available[i,p],witness=hits[i,p]))
                rows.append(field|dict(physical=len(groups),admissible=len(allowed),
                                       permitted="".join(str(j) for j in np.flatnonzero(available[i]))))
    table = pd.DataFrame(rows)
    summary = table.groupby(["stage","active","physical","admissible"]).size().rename("paths").reset_index()
    print(summary.to_string(index=False),flush=True)
    if not pilot:
        for name,items in (("tests",tests),("paths",table),("summary",summary),("schedules",schedules),("metrics",metrics)):
            pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(a.root,a.pilot)
