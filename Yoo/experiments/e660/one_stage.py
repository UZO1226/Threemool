"""Certify attainable two-horizon outcomes with a shared table at just one stage."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e657 import capacity as cap
from e652 import repair_bounds as repair

policy, fb = cap.policy,cap.fb
LIMIT = np.tile(policy.LIMIT,2)


def menus(clock,x,y):
    if clock==45:
        for rule in cap.EARLY:
            parent = rule[x]
            yield np.minimum(2*parent[:,None]+[0,1],6)
    else:
        for rule in cap.LATE:
            ordinary = 2*np.arange(3)+rule[y]
            yield np.column_stack((ordinary,np.full(len(x),6)))


def solve(terms):
    zeros = np.zeros(terms.shape[:2],int)
    route = None
    if np.all(terms.min(axis=1).sum(axis=0)<=LIMIT+1e-9):
        uniform = np.flatnonzero((terms.sum(axis=0)<=LIMIT+1e-9).all(axis=1))
        if len(uniform):
            route = np.full(len(terms),uniform[0])
        else:
            route,_ = repair.first.prefix.omissions.solve(terms,zeros)
    if route is not None:
        assert (terms[np.arange(len(terms)),route].sum(axis=0)<=LIMIT+1e-8).all()
    # Use the independent substitution formulation even for the floor rejections.
    assert (repair.substitute(terms,zeros) is not None)==(route is not None)
    return route


def run(root,pilot):
    data,obs,_,_ = fb.prev.load(root)
    later = fb.cluster.histories(root,data)[1]
    x,y = cap.partitions(obs,later,"expanded")
    decision_rows = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    records,solutions = [],{}
    for key,rows in data.frame.groupby(policy.KEY).indices.items():
        if pilot and key[0]!=11:
            continue
        d = data.delta[rows].copy()
        base = data.neutral[rows,:,0].mean(axis=0)
        d[...,0] *= 100/base
        full = (cap.scores(x[rows],y[rows],d)<=policy.LIMIT+1e-9).all(axis=(1,2)).reshape(-1,16)
        day,member,paths,off,_,_ = fb.prev.options.cell(root,key,decision_rows,feedback)
        np.testing.assert_array_equal(data.frame.iloc[rows][policy.ID],pd.DataFrame(dict(day=day,member=member)))
        rr = np.arange(len(rows))
        for clock in (45,60):
            implied = full.any(axis=int(clock==45))
            for index,menu in enumerate(menus(clock,x[rows],y[rows])):
                cost = d[rr[:,None],menu].reshape(*menu.shape,-1)/len(rows)
                take = solve(cost)
                possible = take is not None
                assert not implied[index] or possible
                records.append(dict(zip(policy.KEY,key))|dict(clock=clock,rule=index,possible=possible))
                if possible:
                    arms = menu[rr,take]
                    outcomes = []
                    for end in policy.first.ENDS:
                        neutral = policy.first.costs(off,end).mean(axis=0)
                        diff = policy.first.costs(paths[np.array(fb.prev.MENU)[arms],rr],end).mean(axis=0)-neutral
                        saving = -100*diff[0]/neutral[0]
                        assert saving>=.5-1e-8 and (diff[1:]<=policy.LIMIT[1:]+1e-8).all()
                        outcomes.append(dict(end=end,saving=saving)|dict(zip(policy.first.FIELDS,diff)))
                    solutions[key,clock,index] = (day,member,arms,outcomes)
    frozen = cap.rule_id("expanded")
    counts = pd.DataFrame(records)
    summary,details,choices,metrics = [],[],[],[]
    for clock,frame in counts.groupby("clock"):
        learned = frozen//16 if clock==45 else frozen%16
        for scope in ("fit","check","both"):
            sub = frame if scope=="both" else frame[frame.stage==scope]
            feasible = sub.groupby(["rule","seed"]).possible.all().unstack("seed")
            best = feasible.sum(axis=1).idxmax()
            winners = feasible.loc[best]
            summary.append(dict(clock=clock,scope=scope,common=int(winners.sum()),separate=int(feasible.any().sum()),
                                four=int((feasible.sum(axis=1)>=4).sum()),learned=int(feasible.loc[learned].sum()),
                                rule=best,seeds="|".join(map(str,winners.index[winners]))))
            for seed,n in feasible.sum(axis=0).items():
                details.append(dict(clock=clock,scope=scope,seed=seed,possible_tables=n,learned=feasible.loc[learned,seed]))
            for key in sub.groupby(policy.KEY).groups:
                if not winners[key[0]]:
                    continue
                day,member,arms,outcomes = solutions[key,clock,best]
                tag = dict(zip(policy.KEY,key))|dict(clock=clock,scope=scope,rule=best)
                choices.extend(tag|dict(day=d,member=m,arm=a) for d,m,a in zip(day,member,arms))
                metrics.extend(tag|o for o in outcomes)
    print(pd.DataFrame(summary).to_string(index=False))
    if not pilot:
        for name,items in (("cells",counts),("bounds",summary),("by_seed",details),("choices",choices),("metrics",metrics)):
            pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
        run(args.root,args.pilot)
