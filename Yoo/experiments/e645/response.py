"""Enumerate two-stage controllers using only changes observable at each decision."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e643 import two_stage as policy

PAIRS = {"nh_do": (1, 2), "nh_volume": (1, 0), "do_volume": (2, 0)}
EARLY = np.array(list(product(range(3), repeat=4)))
LATE = np.array(list(product(range(2), repeat=4)))
GROUPS = list(product(PAIRS, repeat=2))
RULES = len(EARLY) * len(LATE)


def rise(before, after):
    delta = after - before
    return delta > np.array([4.0, .01, .01])  # quarter-hour volume increase greater than 1 m3


def bins(values, pair):
    left, right = PAIRS[pair]
    return 2 * values[..., left].astype(int) + values[..., right]


def unpack(rule_id):
    group, rule = divmod(rule_id, RULES)
    a, b = divmod(rule, len(LATE))
    return *GROUPS[group], EARLY[a], LATE[b]


def actions(obs, rule_id):
    first, later, early, late = unpack(rule_id)
    before, after = obs
    parent = early[bins(before, first)]
    reached = after[np.arange(len(parent)), parent]
    return 2 * parent + late[bins(reached, later)]


def score_rules(obs, deltas):
    before, after = obs
    scores = []
    for first, second in GROUPS:
        x, y = bins(before, first), bins(after, second)
        # Accumulate physical costs per first bin, requested parent, and late table.
        sums = np.zeros((4, 3, len(LATE), 2, 4))
        for k in range(4):
            rows = np.flatnonzero(x == k)
            for parent in range(3):
                for state in range(4):
                    subset = rows[y[rows, parent] == state]
                    both = deltas[subset, 2*parent:2*parent+2].sum(axis=0)
                    sums[k, parent] += both[LATE[:, state]]
        combined = sum(sums[k, EARLY[:, k]] for k in range(4))
        scores.append(combined.reshape(RULES, 2, 4) / len(x))
    return np.concatenate(scores)


def cell(root, key, decisions):
    day, member, code, neutral, parents, traces = policy.plant.load(root, key, decisions)
    rr = np.arange(len(day))
    t = np.where(code, 15 + 6*((code-1)//3), 2)
    inactive = rr[code == 0]
    for trace in traces:
        np.testing.assert_array_equal(trace[inactive], traces[0, inactive])
    for i, p in enumerate(parents):
        np.testing.assert_array_equal(p[rr,t-2], parents[0,rr,t-2])
        np.testing.assert_array_equal(p[rr,t-1], parents[0,rr,t-1])
        for child in traces[2*i:2*i+2]:
            np.testing.assert_array_equal(child[rr,t], p[rr,t])
    x = rise(parents[0,rr,t-2], parents[0,rr,t-1])
    y = rise(parents[:,rr,t-1], parents[:,rr,t]).transpose(1,0,2)
    base = np.stack([policy.first.costs(neutral,e) for e in policy.first.ENDS],axis=1)
    raw = np.stack([np.stack([policy.first.costs(path,e) for e in policy.first.ENDS],axis=1)
                    for path in traces],axis=1)
    delta = raw - base[:,None]
    delta[...,0] *= 100/base[:,:,0].mean(axis=0)
    return (x,y), delta


def run(root, pilot):
    decisions = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    fixed = pd.read_csv(HERE.parent/"e642/metrics.csv").query("tail=='free'").set_index(policy.KEY+["arm","end"]).sort_index()
    keys, physical, cache = [], [], {}
    for key in sorted(decisions.groups):
        if pilot and key[0]!=11:
            continue
        obs, delta = cell(root,key,decisions)
        vals = score_rules(obs,delta)
        for p, b in product(range(3),range(2)):
            row = np.flatnonzero((EARLY==p).all(axis=1))[0]*len(LATE) + np.flatnonzero((LATE==b).all(axis=1))[0]
            ref = fixed.loc[(*key,2*p+b)].loc[list(policy.first.ENDS)]
            np.testing.assert_allclose(vals[row],np.column_stack((-ref.saving,ref[["nh","do","mean_nh"]])),atol=1e-9,rtol=0)
        keys.append(key)
        physical.append(vals)
        cache[key] = obs,delta
    physical = np.stack(physical,axis=1)
    passed = (physical<=policy.LIMIT+1e-9).all(axis=(2,3))
    summary, witnesses, counts = [], [], []
    seeds = sorted(set(k[0] for k in keys))
    for name, group in list(zip(["/".join(g) for g in GROUPS],np.array_split(np.arange(len(passed)),len(GROUPS)))) + [("all",np.arange(len(passed)))]:
        by_seed = []
        for seed in seeds:
            columns = [i for i,k in enumerate(keys) if k[0]==seed]
            feasible = passed[np.ix_(group,columns)].all(axis=1)
            by_seed.append(feasible)
            for stage in ("fit","check","both"):
                idx = [i for i in columns if stage=="both" or keys[i][1]==stage]
                counts.append(dict(inputs=name,seed=seed,stage=stage,both_models=int(passed[np.ix_(group,idx)].all(axis=1).sum())))
        success = np.stack(by_seed,axis=1)
        best = success.sum(axis=1).max()
        # Within joint-count ties prefer more feasible cells, then the first enumerated rule.
        winner = group[np.lexsort((group,-passed[group].sum(axis=1),-success.sum(axis=1)))[0]]
        assert success[group==winner].sum()==best
        first, second, early, late = unpack(winner)
        summary.append(dict(inputs=name,number=len(group),any_by_seed=int(success.any(axis=0).sum()),one_shared=int(best),
                            attainable_cells=int(passed[group].any(axis=0).sum()),best_rule=winner,
                            first_pair=first,second_pair=second,early="".join(map(str,early)),late="".join(map(str,late))))
        for i,key in enumerate(keys):
            obs,delta = cache[key]
            for rule in (winner,group[0],group[len(group)//3],group[-1]):
                a = actions(obs,rule)
                np.testing.assert_allclose(physical[rule,i],delta[np.arange(len(a)),a].mean(axis=0),atol=1e-9,rtol=0)
            if name=="all":
                for clock,v in zip(policy.first.ENDS,physical[winner,i]):
                    witnesses.append(dict(zip(policy.KEY,key))|dict(end=clock,saving=-v[0],nh=v[1],do=v[2],mean_nh=v[3],
                                     possible_rules=int(passed[:,i].sum()),passed_both=passed[winner,i]))
    print(pd.DataFrame(summary).to_string(index=False))
    if not pilot:
        for filename, rows in (("summary",summary),("counts",counts),("metrics",witnesses)):
            pd.DataFrame(rows).to_csv(HERE/f"{filename}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
