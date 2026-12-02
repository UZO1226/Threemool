"""Measure physical interactions and test additive plans on paired closed-loop trajectories."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e417"))
import requirements

prior = requirements.price
capacity = prior.capacity
MASKS = np.flatnonzero(requirements.COUNTS <= 2)
PAIRS = tuple(combinations(range(4), 2))
MEASURES = capacity.report.MEASURES


def additive(values):
    predicted = values.copy()
    for first, second in PAIRS:
        a, b = 1 << first, 1 << second
        predicted[a+b] = values[a]+values[b]-values[0]
    return predicted


def factorial(case, values, seed, stage, world):
    rows = []
    predicted = additive(values)
    for first, second in PAIRS:
        a, b = 1 << first, 1 << second
        at_first = case.actions[a-1]
        alone = case.actions[b-1]
        following = case.actions[b-1+a]
        real_first = at_first[:, 1] > at_first[:, 0]
        original = alone[:, 1] > alone[:, 0]
        after = following[:, 1] > following[:, 0]
        effect = values[a+b]-predicted[a+b]
        unchanged = ~real_first | (~original & ~after)
        np.testing.assert_allclose(effect[unchanged], 0, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(case.paths[a+b, ~real_first], case.paths[b, ~real_first])
        np.testing.assert_array_equal(case.paths[a, ~real_first], case.paths[0, ~real_first])
        for i in np.flatnonzero(case.code):
            support = ("both" if original[i] and after[i] else "lost" if original[i]
                       else "gained" if after[i] else "neither")
            for j,end in enumerate(capacity.ENDS):
                rows.append(dict(seed=seed,stage=stage,world=world,day=case.day[i],member=case.member[i],
                                 first=first+1,second=second+1,end=end,first_executed=real_first[i],support=support,
                                 first_gap=at_first[i,1]-at_first[i,0],alone_gap=alone[i,1]-alone[i,0],
                                 after_gap=following[i,1]-following[i,0],
                                 **dict(zip(MEASURES,effect[i,j]))))
    return rows


def evaluate(selected, outcomes, base):
    mean = outcomes[selected,np.arange(len(selected))].mean(axis=0)
    delta = mean-base
    pct = -100*delta[:,0]/base[:,0]
    safe = (delta[:,1:] <= capacity.LIMIT[1:]+1e-9).all(axis=1)
    return pct, delta, safe


def run(root, seeds, smoke):
    bounds, measured, witness, contrasts = [], [], [], []
    old = pd.read_csv(HERE.parent/"e417"/"bounds.csv").query('k==2 and group=="paired"').set_index(["seed","stage"])
    for seed in seeds:
        for stage in ("fit","check"):
            tag = dict(seed=seed,stage=stage)
            cases = {w:prior.load(root,seed,stage,w) for w in prior.pi.WORLDS}
            reference = cases["raw"]
            costs = {"actual":[], "additive":[]}
            physical, baseline = {}, {}
            for w,c in cases.items():
                for key in ("day","member","code"):
                    np.testing.assert_array_equal(getattr(c,key),getattr(reference,key))
                v = np.stack([capacity.report.physical(c.paths,end) for end in capacity.ENDS],axis=-2)
                physical[w] = dict(actual=v,additive=additive(v))
                baseline[w] = np.stack([capacity.report.physical(c.neutral,end) for end in capacity.ENDS],axis=1)
                contrasts.extend(factorial(c,v,seed,stage,w))
                exact = capacity.contributions(c.paths,c.neutral)
                for name, outcomes in physical[w].items():
                    normalized = outcomes[MASKS]-baseline[w]
                    normalized[...,0] *= 100/baseline[w][...,0].mean(axis=0)
                    values = normalized.transpose(1,0,2,3)/len(c.day)
                    check = exact[:,MASKS] if name=="actual" else additive(exact.swapaxes(0,1))[MASKS].swapaxes(0,1)
                    np.testing.assert_allclose(values,check,atol=1e-10,rtol=0)
                    costs[name].append(values)
            plans = {name:np.concatenate(blocks,axis=2) for name,blocks in costs.items()}
            plans["intersection"] = np.concatenate(list(plans.values()),axis=2)
            counts = {}
            for name,cost in plans.items():
                choice = requirements.exceptions.minimum(cost)
                count = np.inf if choice is None else int(np.count_nonzero(choice))
                counts[name] = count
                if name == "actual":
                    assert count == old.loc[(seed,stage),"changes"]
                half = {k:False for k in costs}
                if choice is not None:
                    selected = MASKS[choice]
                    for i in np.flatnonzero(selected):
                        witness.append(dict(**tag,plan=name,day=reference.day[i],member=reference.member[i],mask=selected[i]))
                    for model in costs:
                        passed = True
                        for world in cases:
                            pct,delta,safe = evaluate(selected,physical[world][model],baseline[world].mean(axis=0))
                            for j,end in enumerate(capacity.ENDS):
                                meets = bool(safe[j] and pct[j]>=.5-1e-8)
                                measured.append(dict(**tag,plan=name,scored=model,world=world,end=end,
                                                     saving_pct=pct[j],safe=safe[j],half=meets,**dict(zip(MEASURES,delta[j]))))
                                passed &= meets
                        half[model] = passed
                    assert (half[name] if name!="intersection" else all(half.values()))
                bounds.append(dict(**tag,plan=name,feasible=choice is not None,changes=count if np.isfinite(count) else None,
                                   actual_pass=half["actual"],additive_pass=half["additive"]))
            assert counts["intersection"]>=max(counts["actual"],counts["additive"])
            print(seed,stage,"verified",flush=True)
            if smoke:
                return
    for name,data in (("bounds",bounds),("metrics",measured),("witness",witness),("contrasts",contrasts)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)
    pd.DataFrame(bounds).groupby(["plan","seed"])[["feasible","actual_pass","additive_pass"]].all().to_csv(HERE/"by_seed.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    main = np.arange(16.,dtype=float)
    constant = np.full(16,4.)
    np.testing.assert_array_equal(additive(main+constant)[MASKS],(main+constant)[MASKS])
    main[3] += 7
    assert main[3]-additive(main)[3] == 7
    run(args.root,range(10,15),args.smoke)
