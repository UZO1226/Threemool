"""Select a complete aeration program at the first decision from past weeks."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e647 import cluster_policy as cluster
from e650 import combined_options as options

policy = cluster.policy
MENU = options.MENUS["early_fixed"]


def load(root):
    data = policy.load(root)
    obs, _ = cluster.histories(root, data)
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    logs = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    extra = np.empty_like(data.delta[:, :1])
    new_path = np.zeros(len(data.frame), bool)
    reference_state = np.empty(len(data.frame), int)
    for key, rows in data.frame.groupby(policy.KEY).indices.items():
        days, members, paths, neutral, _, same = options.cell(root, key, calendar, logs)
        ids = pd.MultiIndex.from_arrays([days, members], names=policy.ID)
        g = logs.get_group(key).set_index(policy.ID).loc[ids]
        np.testing.assert_array_equal(data.frame.iloc[rows][policy.ID], ids.to_frame(index=False))
        reference_state[rows] = g.early_state
        for i, end in enumerate(policy.first.ENDS):
            base = policy.first.costs(neutral, end)
            np.testing.assert_allclose(base, data.neutral[rows, i])
            extra[rows, 0, i] = policy.first.costs(paths[9], end) - base
        new_path[rows] = ~same[:, 9].any(axis=1)
    data.delta = np.concatenate([data.delta, extra], axis=1)
    return data, obs, reference_state, new_path


def states(obs, centers, cutoff):
    if cutoff not in centers.groups:
        return np.zeros(len(obs), int), False
    c = centers.get_group(cutoff).sort_values("state")
    physical = np.stack([np.fromstring(v, sep="|") for v in c.center])
    scale = np.fromstring(c.scale.iloc[0], sep="|")
    return (((obs[:, None] - physical) / scale)**2).sum(axis=2).argmin(axis=1), True


def totals(data, rows, state, tables):
    amounts = np.zeros((len(tables), 2, 4))
    for s in range(tables.shape[1]):
        subset = rows[state[rows] == s]
        amounts += data.delta[subset].sum(axis=0)[tables[:, s]]
    amounts /= len(rows)
    amounts[..., 0] *= 100 / data.neutral[rows, :, 0].mean(axis=0)
    return amounts


def fit(data, train, state, tables):
    worst, air = np.zeros(len(tables)), np.full(len(tables), -np.inf)
    for group in data.frame.iloc[train].groupby(policy.KEY).indices.values():
        norm = (totals(data, train[group], state, tables) - policy.LIMIT) / policy.SCALE
        worst = np.maximum(worst, norm.max(axis=(1, 2)))
        air = np.maximum(air, norm[..., 0].max(axis=1))
    distinct = [len(set(t)) for t in tables]
    best = np.lexsort((np.arange(len(tables)), distinct, air.round(10), worst.round(10)))[0]
    return tables[best]


def run(root, pilot):
    data, obs, expected_state, new_path = load(root)
    frame = data.frame
    dates = pd.to_datetime(frame.day)
    cuts = dates.where(frame.stage.eq("fit"), dates[frame.stage.eq("check")].min())
    cuts -= pd.to_timedelta(cuts.dt.weekday, unit="D")
    centers = pd.read_csv(HERE.parent/"e647/centers.csv").query("method=='both' and minute==45").groupby("cutoff")
    grids = {w:np.array(list(product(range(w), repeat=4))) for w in (6, 7)}
    logs, rules, metrics = [], [], []
    for cutoff, rows in frame.groupby(cuts).indices.items():
        train = np.flatnonzero(frame.stage.eq("fit") & (dates + pd.Timedelta(days=1) < cutoff))
        date = str(cutoff.date())
        state, ready = states(obs, centers, date)
        np.testing.assert_array_equal(state[rows], expected_state[rows])
        if pilot:
            rows = rows[frame.seed.to_numpy()[rows] == 11]
        for width, grid in grids.items():
            table = fit(data, train, state, grid) if ready else grid[0]
            rules.append(dict(cutoff=date, days=frame.iloc[train].day.nunique(), width=width,
                              programs="|".join(map(str, table))))
            arms = table[state[rows]]
            logs.append(frame.iloc[rows].assign(row=rows, cutoff=date, state=state[rows],
                                                 width=width, arm=arms, novel=(arms==6)&new_path[rows]))
    logs = pd.concat(logs)
    for key, group in logs.groupby(policy.KEY + ["width"]):
        tag = dict(zip(policy.KEY + ["width"], key))
        rows = group.row.to_numpy()
        taken = np.eye(7)[group.arm]
        matched = taken.copy()
        for idx in group.groupby(["day", "category"]).indices.values():
            matched[idx] = taken[idx].mean(axis=0)
            np.testing.assert_allclose(matched[idx].sum(axis=0), taken[idx].sum(axis=0))
        for method, weights in (("sensor", taken), ("matched", matched)):
            metrics.extend(cluster.metrics(data, rows, weights, tag | dict(method=method)))
    table = pd.DataFrame(metrics)
    seed = table.groupby(["width","method","seed","stage"]).half.all().unstack("stage")
    seed["joint"] = seed.all(axis=1)
    print(table.groupby(["width","method","stage","end"]).half.sum().unstack(["stage","end"]))
    print(seed.groupby(["width","method"]).sum())
    if not pilot:
        for name, values in (("rules",rules),("decisions",logs.drop(columns="row")),
                             ("metrics",table),("by_seed",seed.reset_index())):
            pd.DataFrame(values).to_csv(HERE/f"{name}.csv",index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
