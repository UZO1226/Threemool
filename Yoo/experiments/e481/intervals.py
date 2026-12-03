"""Find the fewest observed-load intervals that can meet all physical constraints."""
import argparse
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e472"))
import information as info

EPS = 1e-9
FEATURES = ("load", "flow", "concentration", "shifted_load")


def options(blocks):
    if not len(blocks):
        return np.zeros((1, 0), int), np.zeros((1, blocks.shape[-1]))
    indices = np.array(list(product(range(blocks.shape[1]), repeat=len(blocks))))
    return indices, blocks[np.arange(len(blocks)), indices].sum(1)


def solve(values, costs, limit):
    # Each row already contains its date's share of the stage-specific totals.
    vals, groups = np.unique(values, return_inverse=True)
    grouped = np.zeros((len(vals), *costs.shape[1:]))
    np.add.at(grouped, groups, costs)
    prefix = np.concatenate((np.zeros_like(grouped[:1]), np.cumsum(grouped, axis=0)))
    for size in range(1, min(4, len(vals)) + 1):
        for cuts in combinations(range(1, len(vals)), size - 1):
            endpoints = np.array([0, *cuts, len(vals)])
            blocks = np.diff(prefix[endpoints], axis=0)
            if np.any(blocks.min(1).sum(0) > limit + EPS):
                continue
            mid = size // 2
            left_id, left = options(blocks[:mid])
            right_id, right = options(blocks[mid:])
            possible = np.flatnonzero(np.all(left + right.min(0) <= limit + EPS, axis=1))
            for i in possible:
                matches = np.flatnonzero(np.all(left[i] + right <= limit + EPS, axis=1))
                if len(matches):
                    return vals[np.array(cuts, int)], np.r_[left_id[i], right_id[matches[0]]]
    return None


def test():
    rng = np.random.default_rng(481)
    for _ in range(20):
        x = np.array([0., 1., 1., 2., 3., 4.])
        cost = rng.normal(size=(len(x), 3, 3))
        limit = rng.normal(size=3) - 1.
        expected = 5
        for rule in product(range(3), repeat=5):
            size = 1 + np.count_nonzero(np.diff(rule))
            if size < expected and np.all(cost[np.arange(len(x)), np.array(rule)[x.astype(int)]].sum(0) <= limit + EPS):
                expected = size
        actual = solve(x, cost, limit)
        assert (5 if actual is None else len(actual[1])) == expected


def stage_data(root, seed, stage, timings):
    cases = [info.read(root, seed, stage, w) for w in info.assign.WORLDS]
    days, _, codes = cases[0][:3]
    active_days = np.unique(days[codes > 0])
    day_cost = np.concatenate([case[4] for case in cases], axis=2)
    with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_raw.npz") as tree:
        sensors = tree["sensors"][0]
    flow, conc, costs = [], [], []
    for day in active_days:
        rows = days == day
        measured, = np.unique(sensors[rows, 5])
        flow.append(measured)
        conc.append(np.float32(timings.loc[(seed, stage, day), "current"] / 50.))
        costs.append(day_cost[rows].sum(0))
    fixed = day_cost[codes == 0]
    np.testing.assert_allclose(fixed, np.broadcast_to(fixed[:, :1], fixed.shape), rtol=0, atol=0)
    load = np.asarray(flow, float) * np.asarray(conc, float)
    features = dict(flow=flow, concentration=conc, load=load, shifted_load=np.roll(load, 1))
    return dict(days=active_days, features=features, costs=np.array(costs).reshape(len(load), len(info.MASKS), -1),
                fixed=fixed[:, 0].sum(0).ravel(), cases=cases)


def audit(stage, active_choice):
    output = []
    for case in stage["cases"]:
        days, _, codes, _, _, paths, neutral = case
        ids = np.zeros(len(days), int)
        valid = codes > 0
        ids[valid] = active_choice[np.searchsorted(stage["days"], days[valid])]
        chosen = paths[ids, np.arange(len(days))]
        for end in (95, 120):
            base = info.assign.raw.measures(neutral[:, :end]).mean(0)
            delta = info.assign.raw.measures(chosen[:, :end]).mean(0) - base
            delta[0] *= 100 / base[0]
            output.extend(delta)
    return np.array(output)


def run(root, seed):
    timing = pd.read_csv(HERE.parent/"e478"/"timing.csv").set_index(["seed", "stage", "day"])
    anchor = pd.read_csv(HERE.parent/"e472"/"bounds.csv").query("method=='day' and seed==@seed").set_index("stage")
    tables = {s: stage_data(root, seed, s, timing) for s in ("fit", "check")}
    results, witnesses = [], []
    for name, stages in (("fit", ["fit"]), ("check", ["check"]), ("both", ["fit", "check"])):
        selected = [tables[s] for s in stages]
        width = selected[0]["costs"].shape[-1]
        costs = np.concatenate([np.pad(t["costs"], ((0,0),(0,0),(i*width,(len(stages)-1-i)*width)))
                                for i,t in enumerate(selected)])
        fixed = np.concatenate([t["fixed"] for t in selected])
        limits = np.tile(info.LIMIT, len(fixed)//len(info.LIMIT))
        for feat in FEATURES:
            values = np.concatenate([t["features"][feat] for t in selected])
            result = solve(values, costs, limits-fixed)
            ctx = dict(seed=seed, stage=name, feature=feat)
            results.append(dict(**ctx, feasible=result is not None,
                                intervals=None if result is None else len(result[1])))
            if result is None:
                continue
            edges, rule = result
            picks = rule[np.searchsorted(edges, values, side="right")]
            for s,t,chunk in zip(stages, selected, np.split(picks, np.cumsum([len(t["days"]) for t in selected])[:-1])):
                recovered = audit(t, chunk)
                computed = t["fixed"] + t["costs"][np.arange(len(chunk)), chunk].sum(0)
                np.testing.assert_allclose(computed, recovered, atol=1e-8, rtol=0)
                assert (recovered <= np.tile(info.LIMIT, width//4) + 1e-8).all()
                assert anchor.loc[s, "passed"]
                for day,value,pick in zip(t["days"],t["features"][feat],chunk):
                    witnesses.append(dict(**ctx, period=s, day=day, value=value, mask=info.MASKS[pick],
                                          cuts=" ".join(map(str,edges)), rule=" ".join(map(str,info.MASKS[rule]))))
        print(seed, name, "checked", flush=True)
    b = pd.DataFrame(results)
    flags = b.pivot(index="feature",columns="stage",values="feasible")
    assert (~flags.both | (flags.fit & flags.check)).all()
    dest = root/"e481_load_intervals"/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    b.to_csv(dest/"bounds.csv",index=False)
    pd.DataFrame(witnesses,columns=["seed","stage","feature","period","day","value","mask","cuts","rule"]).to_csv(
        dest/"witness.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    test()
    if args.seed is not None:
        run(args.root,args.seed)
    elif not args.self_test:
        for output in ("bounds","witness"):
            pd.concat([pd.read_csv(args.root/"e481_load_intervals"/f"s{s}"/f"{output}.csv")
                       for s in range(10,15)],ignore_index=True).to_csv(HERE/f"{output}.csv",index=False)
