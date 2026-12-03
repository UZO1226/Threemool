"""Rebuild e591 decisions, expected shuffled outcomes, and e592 physical witnesses."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e581.verify import integrate
from e590.verify import scalar_case

COLS = ["air", "nh", "do", "mean_nh", "saving"]
SENSORS = ["nh", "max_do", "change_nh", "change_do", "volume", "guard_delta"]


def match(measured, baseline, record):
    diff = measured - baseline
    saving = -100 * diff[0] / baseline[0]
    safe = (diff[1:] <= np.array([0, 0, .05]) + 1e-9).all()
    np.testing.assert_allclose(np.r_[diff, saving], record[COLS].to_numpy(float), atol=1e-8, rtol=0)
    assert safe == record.water and (safe and saving >= .5-1e-9) == record.half


def verify(root):
    read = lambda path: pd.read_csv(path, float_precision="round_trip")
    decisions = read(HERE.parent/"e591"/"decisions.csv")
    prior = read(HERE.parent/"e591"/"metrics.csv").set_index(["seed","stage","world","method","end"])
    metrics = read(HERE/"metrics.csv").set_index(["seed","stage","horizon","scope","world","end"])
    bounds = read(HERE/"bounds.csv").set_index(["seed","stage","horizon","scope"])
    witnesses = read(HERE/"choices.csv")
    prior_count = current_count = 0
    for (seed, stage), records in decisions.groupby(["seed","stage"]):
        saved = witnesses.query("seed == @seed and stage == @stage")
        changes = {}
        for world, logs in records.groupby("world"):
            (day, member, routes, paths, off), code, parent = scalar_case(root,seed,stage,world)
            routes = routes[27:]
            rr = np.arange(len(day))
            active = rr[code != 0]
            step = np.maximum(0,14 + 6*((code-1)//3))
            key = list(zip(day,member))
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as src:
                actions = src["actions"]
            for method, g in logs.groupby("method"):
                g = g.set_index(["day","member"]).loc[[key[r] for r in active]]
                labels = np.zeros(len(day), dtype=int)
                for r, row in zip(active,g.itertuples()):
                    t = step[r]
                    now = paths[0,r,t-1,1:].astype(np.float32).astype(float)
                    before = paths[0,r,t-3,1:].astype(np.float32).astype(float)
                    low, high, _, _, base = actions[0,r]
                    obs = np.r_[now, now-before, .25*paths[0,r,t-2:t,0].sum(), high-base+low-base]
                    np.testing.assert_allclose(obs,[getattr(row,k) for k in SENSORS],atol=1e-8,rtol=0)
                    assert row.parent == parent[r]
                    assert not row.days or np.datetime64(row.latest)+1 < np.datetime64(day[r])
                    labels[r] = row.left if row.field == -1 or obs[row.field] <= row.threshold else row.right
                    assert labels[r] == row.program
                masks = routes[labels,rr]
                if method == 'free_tree':
                    frozen = labels.copy()
                for end in (95,120,191):
                    baseline = integrate(off,end)
                    match(integrate(paths[masks,rr],end),baseline,prior.loc[seed,stage,world,method,end])
                    prior_count += 1
                    if method != 'free_tree':
                        continue
                    expected = np.zeros(4)
                    for date in np.unique(day):
                        group = rr[day == date]
                        outcomes = []
                        for assigned in set(permutations(labels[group])):
                            outcomes.append(integrate(paths[routes[assigned,group],group],end))
                        expected += np.mean(outcomes,axis=0)*len(group)/len(rr)
                    match(expected,baseline,prior.loc[seed,stage,world,'shuffle',end])
                    prior_count += 1
            for (horizon,scope), saved_group in saved.groupby(["horizon","scope"]):
                g = saved_group.set_index(["day","member"]).loc[key]
                first, tail = np.divmod(g.override.to_numpy(),9)
                labels = 8*np.where(first,first-1,frozen//8) + np.where(tail,tail-1,frozen%8)
                masks = routes[labels,rr]
                different = paths[masks,rr,step,0] != paths[routes[frozen,rr],rr,step,0]
                changes.setdefault((horizon,scope),np.zeros(len(rr),bool))[:] |= different
                for end in ((95,120) if horizon == 'original' else (95,120,191)):
                    match(integrate(paths[masks,rr],end),integrate(off,end),metrics.loc[seed,stage,horizon,scope,world,end])
                    current_count += 1
        for (horizon,scope), different in changes.items():
            g = saved.query("horizon == @horizon and scope == @scope").set_index(["day","member"]).loc[key]
            np.testing.assert_array_equal(different,g.changed)
            if scope == 'fewest':
                assert different.sum() == bounds.loc[seed,stage,horizon,scope].minimum_changes
    assert prior_count == len(prior) == 300 and current_count == len(metrics)
    print(f"Reconstructed {prior_count} policy endpoints and {current_count} repair endpoints")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
