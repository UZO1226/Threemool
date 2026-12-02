"""Maximize the worst-period saving among fixed tables of observed 15-minute responses."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e396"))
from exceptions import capacity, directions, MENUS, NAMES

SCHEMES = {"response": 2, "delivery_response": 3, "delivery_response_alarm": 5}
CANDIDATES = ("stop_both", "stop_raise", "all")


def read(root, seed, stage, world):
    day, member, code, arms = directions.load(root, seed, stage, world)
    with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as archive:
        for field, expected in (("day",day), ("member",member), ("code",code)):
            np.testing.assert_array_equal(archive[field], expected)
        paths = archive["paths"]
    active = code > 0
    rows = np.flatnonzero(active)
    t = 6*((code[rows]-1)//3)+12
    at = paths[0,rows,t]
    sensors = at[:,1:].astype(np.float32)
    before = paths[0,rows,t-1,1:].astype(np.float32)
    base = arms["off"][rows,t,0]
    assert np.all(at[:,0] <= base)
    bits = np.column_stack((sensors > before, at[:,0] < base, sensors[:,0] > 4, sensors[:,1] > 2))
    encoded = np.zeros(len(day),int)
    encoded[rows] = bits @ (2**np.arange(5))
    neutral = arms["off"]
    cost = capacity.contributions(paths, neutral)
    assert not cost[~active].any()
    return active, encoded, cost, paths, neutral


def exhaustive(cost):
    n,k = cost.shape[:2]
    assert n <= 8 and k == 3
    p = np.array(list(product(range(k), repeat=n)))
    total = cost[np.arange(n),p].sum(axis=1)
    legal = (total[...,1:] <= capacity.LIMIT[1:]+1e-9).all(axis=(1,2))
    if legal.any():
        return float((-total[legal,:,0]).min(axis=1).max())
    return None


def run(root):
    results, rules, verified = [], [], []
    for seed in range(10,15):
        data = {(stage,world):read(root,seed,stage,world)
                for stage,world in product(("fit","check"), ("raw","refit"))}
        for scheme,bits in SCHEMES.items():
            modulus = 2**bits
            occupied = np.unique(np.concatenate([z[active]%modulus for active,z,*_ in data.values()]))
            per_case = []
            for active,z,cost,_,_ in data.values():
                per_case.append(np.stack([cost[active & (z%modulus==g)].sum(axis=0) for g in occupied]))
            common = np.concatenate(per_case,axis=2)
            for menu in CANDIDATES:
                names = MENUS[menu]
                ids = np.array([NAMES.index(name) for name in names])
                costs = common[:,ids]
                _, bound, pick = capacity.optimize(costs)
                if bits <= 3 and menu == "stop_both":
                    enum = exhaustive(costs)
                    assert (bound is None) == (enum is None)
                    if bound is not None:
                        np.testing.assert_allclose(enum,bound,atol=1e-7,rtol=0)
                key = dict(seed=seed,scheme=scheme,menu=menu)
                results.append(dict(**key, occupied=len(occupied), feasible=bound is not None,
                                    worst_pct=bound, half=bound is not None and bound>=.5-1e-8))
                if pick is None:
                    continue
                mapping = np.zeros(modulus,int)
                mapping[occupied] = ids[pick]
                rules.extend(dict(**key,cell=g,choice=NAMES[mapping[g]]) for g in occupied)
                worst = np.inf
                for (stage,world),(active,z,_,paths,neutral) in data.items():
                    choices = np.where(active,mapping[z%modulus],0)
                    trace = paths[choices,np.arange(len(z))]
                    for end in capacity.ENDS:
                        base = capacity.report.physical(neutral,end).mean(axis=0)
                        delta = capacity.report.physical(trace,end).mean(axis=0)-base
                        assert (delta[1:]<=capacity.LIMIT[1:]+1e-8).all()
                        pct = -100*delta[0]/base[0]
                        worst = min(worst,pct)
                        verified.append(dict(**key,stage=stage,world=world,end=end,saving_pct=pct,
                                             **dict(zip(capacity.report.MEASURES,delta))))
                np.testing.assert_allclose(worst,bound,atol=1e-7,rtol=0)
    df = pd.DataFrame(results)
    for _, group in df.groupby(["seed","menu"]):
        s = group.set_index("scheme").worst_pct.reindex(SCHEMES).fillna(-1e10)
        assert (np.diff(s)>=-1e-7).all()
    for _, group in df.groupby(["seed","scheme"]):
        s = group.set_index("menu").worst_pct.fillna(-1e10)
        assert (s <= s["all"]+1e-7).all()
    for name,table in (("bounds",df),("tables",pd.DataFrame(rules)),("metrics",pd.DataFrame(verified))):
        table.to_csv(HERE/(name+".csv"),index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
