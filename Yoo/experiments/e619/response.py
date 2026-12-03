"""Learn a continuous choice of rank probabilities from completed aeration weeks."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e618 import context

mix = context.mixture
P = [f"p{i}" for i in range(5)]


def ratio(values, low, high):
    if high == low:
        return np.zeros(len(values))
    return np.interp(abs(values), [low, high], [0., 1.])


def fallback(g, global_prob, plans):
    return np.stack([plans.get(parent, global_prob) if parent >= 0 else mix.EYE[0] for parent in g.parent])


def train(donors, cutoff):
    _, global_prob, plans, dates = mix.train(donors, cutoff)
    rules = {}
    if not dates:
        return global_prob, plans, rules, dates
    samples = []
    for f, delta, base, _ in donors:
        eligible = f.day.to_numpy(dtype="datetime64[D]") + 1 < cutoff
        g = f.loc[eligible].reset_index(drop=True)
        cost = delta[eligible, :, :2].copy() / len(g)
        cost[..., 0] *= 100 / base[eligible, :2, 0].mean(axis=0)
        samples.append((g, cost))
    history = pd.concat([g for g, _ in samples]).query("parent>=0")
    counts = history.groupby(["state", "world"]).day.nunique().unstack(fill_value=0)
    supported = counts.index[counts.min(axis=1) >= 2].tolist()
    if not supported:
        return global_prob, plans, rules, dates
    fixed = []
    by_state, endpoints = [], []
    for g, cost in samples:
        p = fallback(g, global_prob, plans)
        outside = ~g.state.isin(supported)
        fixed.append((cost[outside] * p[outside, :, None, None]).sum(axis=(0, 1)))
    for state in supported:
        low, high = np.quantile(history.loc[history.state == state, "change_nh"].abs(), [.1, .9])
        small, large = [], []
        for g, cost in samples:
            mask = (g.state == state).to_numpy()
            alpha = ratio(g.change_nh.to_numpy()[mask], low, high)
            small.append((cost[mask] * (1-alpha)[:, None, None, None]).sum(axis=0))
            large.append((cost[mask] * alpha[:, None, None, None]).sum(axis=0))
        by_state.append(np.stack([np.concatenate(small, axis=1), np.concatenate(large, axis=1)]))
        endpoints.append((low, high))
    effects = np.stack(by_state)
    fixed_cost = np.concatenate(fixed)
    constant = mix.solve(effects.sum(axis=1), fixed_cost)
    smooth = mix.solve(np.concatenate(by_state), fixed_cost).reshape(len(supported),2,5)
    for state, knots, p, ends in zip(supported, endpoints, constant, smooth):
        rules[state] = (*knots, p, *ends)
    return global_prob, plans, rules, dates


def run(root, pilot):
    frame, bank = context.load(root, range(10, 15))
    frame["state"] = np.where(frame.parent >= 0, 10*frame.parent + 2*frame.delivery + frame.rising, -1)
    assert frame.groupby("state")[["parent", "delivery", "rising"]].nunique().le(1).all().all()
    groups = {k:g.reset_index(drop=True) for k,g in frame.groupby(["seed", "stage", "world"], sort=False)}
    donors = [(g, *bank[key], None) for key, g in groups.items() if key[1] == "fit"]

    @lru_cache(None)
    def policy(cutoff):
        return train(donors, cutoff)

    prior = pd.read_csv(mix.HERE / "metrics.csv").set_index(["seed","stage","world","method","end"])
    records, metrics, coefficients = [], [], []
    for key, g in groups.items():
        seed, stage, world = key
        if pilot and seed != 10:
            continue
        delta, base = bank[key]
        q = {name:np.tile(mix.EYE[0], (len(g), 1)) for name in ("table","plan","constant","smooth")}
        metadata = []
        for row in g.itertuples():
            date = g.day.min() if stage == "check" else row.day
            cutoff = mix.part.late.gate.monday(np.datetime64(date, "D"))
            global_prob, plans, rules, dates = policy(cutoff)
            p = plans.get(row.parent, global_prob) if row.parent >= 0 else mix.EYE[0]
            q["plan"][row.Index] = q["constant"][row.Index] = q["smooth"][row.Index] = p
            alpha = 0.
            if row.state in rules:
                lo, hi, fixed, first, last = rules[row.state]
                alpha = ratio(np.array([row.change_nh]), lo, hi)[0]
                q["constant"][row.Index] = fixed
                q["smooth"][row.Index] = (1-alpha)*first + alpha*last
            metadata.append(dict(seed=seed, stage=stage, world=world, day=row.day, member=row.member,
                                 state=row.state, cutoff=str(cutoff), days=len(dates), latest=max(dates, default=""),
                                 local=row.state in rules, alpha=alpha))
        by = ["day", "state"]
        smooth = pd.DataFrame(q["smooth"], columns=P)
        shuffled = smooth.join(g[by]).groupby(by)[P].transform("mean")
        np.testing.assert_allclose(shuffled.join(g[by]).groupby(by)[P].sum(),
                                   smooth.join(g[by]).groupby(by)[P].sum(), atol=1e-10, rtol=0)
        q["shuffle"] = shuffled.to_numpy()
        for name, prob in q.items():
            np.testing.assert_allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-9)
            assert prob.min() >= 0
            rows = list(mix.metric_rows(delta, base, prob, dict(seed=seed,stage=stage,world=world,method=name)))
            if name in ("table","plan"):
                fields = ["air","nh","do","mean_nh","saving"]
                for row in rows:
                    ref = prior.loc[(*key,name,row["end"]), fields]
                    np.testing.assert_allclose([row[f] for f in fields],ref.to_numpy(float),atol=1e-8,rtol=0)
            metrics.extend(rows)
            if name in ("constant","smooth","shuffle"):
                records.append(pd.DataFrame(metadata).assign(method=name, **dict(zip(P,prob.T))))
    for cutoff in sorted({d for df in records for d in df.cutoff.unique()}):
        _, _, rules, dates = policy(np.datetime64(cutoff))
        for state, (lo, hi, const, small, large) in rules.items():
            for role,p in (("constant",const),("small",small),("large",large)):
                coefficients.append(dict(cutoff=cutoff, dates="|".join(map(str, dates)), state=state, low=lo, high=hi,
                                         role=role, **dict(zip(P,p))))
    result = pd.DataFrame(metrics)
    print(result.query("end<=120").groupby(["method","seed"]).half.all().groupby("method").sum().to_string())
    if not pilot:
        result.to_csv(HERE/"metrics.csv", index=False)
        pd.concat(records).to_csv(HERE/"decisions.csv", index=False)
        pd.DataFrame(coefficients).to_csv(HERE/"coefficients.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
