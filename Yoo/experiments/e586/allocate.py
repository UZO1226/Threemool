"""Select an executable guarded feedback program with completed days as proxy recipients."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e583 import priced
past = priced.past
PROJECT = "e586_proxy_day_allocation"
METHODS = ("current", "price", "allocated")


def forced_values(current, proxy):
    n, k, width = proxy.shape
    equality = np.column_stack((np.repeat(np.eye(n), k, axis=1), np.zeros(n)))
    limits = np.column_stack((proxy.reshape(n*k, width).T, -np.ones(width)))
    bounds = [(0., 1.)]*(n*k) + [(None, None)]
    unique, inverse = np.unique(current, axis=0, return_inverse=True)
    values = []
    for fixed in unique:
        sol = linprog(np.r_[np.zeros(n*k), 1.], A_ub=limits, b_ub=-fixed,
                      A_eq=equality, b_eq=np.ones(n), bounds=bounds, method="highs")
        assert sol.success, sol.message
        mix = sol.x[:-1].reshape(n, k)
        np.testing.assert_allclose(mix.sum(1), 1., atol=1e-7, rtol=0)
        actual = (fixed + (mix[:, :, None]*proxy).sum(axis=(0, 1))).max()
        np.testing.assert_allclose(actual, sol.fun, atol=3e-7, rtol=0)
        values.append(actual/(n+1))
    return np.array(values)[inverse]


def normalized(costs, volume):
    physical = costs.copy()
    physical[..., 0] *= 100/volume
    return (physical-priced.TARGET)/priced.SCALE


def decisions(current, proxy):
    weights = priced.prices(np.concatenate((current[None], proxy)))
    objectives = (current.max(1), current @ weights, forced_values(current, proxy))
    air = current[:, ::4].max(1).round(8)
    rank = np.array([np.count_nonzero(p) for p in past.control.PROGRAMS])
    return {method: int(np.lexsort((np.arange(len(rank)), rank, air, cost.round(8)))[0])
            for method, cost in zip(METHODS, objectives)}


def shuffle_metrics(paths, neutral, routes, labels, days, active, info):
    physical = past.physical(paths)
    r = np.arange(len(days))
    expected = physical[routes[labels, r], r].copy()
    for date in np.unique(days[active]):
        idx = active[days[active] == date]
        assignments = routes[labels[idx, None], idx]
        expected[idx] = physical[assignments, idx].mean(0)
    off = past.physical(neutral)
    for j, end in enumerate((95, 120)):
        diff = (expected[:, j]-off[:, j]).mean(0)
        gain = -100*diff[0]/off[:, j, 0].mean()
        safe = (diff[1:] <= np.array([0., 0., .05])+1e-9).all()
        yield dict(**info, method="shuffle", end=end, saving=gain, water=safe, half=safe and gain>=.5-1e-9,
                   **dict(zip(("air", "nh", "do", "mean_nh"), diff)))


def run(root, seed, pilot, *, chooser=decisions, methods=METHODS, project=PROJECT, primary="allocated"):
    archives = [past.Archive(root, seed, w) for w in past.dose.pi.WORLDS]
    a, b = archives
    for col in ("day", "member"):
        np.testing.assert_array_equal(getattr(a, col), getattr(b, col))
    study = past.dose.pi.HistoricalStudy(seed, root/project)
    previous = pd.read_csv(past.HERE/"decisions.csv").query("seed==@seed")
    metrics, records = [], []
    for stage in ("fit", "check"):
        for world in past.dose.pi.WORLDS:
            info = past.dose.program(root, f"s{seed}", stage, world)
            day, member, code, _, state, _, baseline = info
            keys = dict(seed=seed, stage=stage, world=world)
            _, _, routes, paths, neutral, _ = priced.grouped.load_run(root, seed, stage, world)
            dates = day.astype("datetime64[D]")
            blocked = np.unique(np.r_[dates-1, dates, dates+1])
            old = previous.query("stage==@stage and world==@world").set_index(["day", "member"])
            supported = np.flatnonzero(state["neighbors"] > 0)
            steps = 15+6*((code[supported]-1)//3)
            queries = past.features(baseline[supported], steps)
            output = {m: np.zeros(len(day), int) for m in methods}
            for r, query in zip(supported, queries):
                date = dates[r]
                mature = (a.day+1 < date) & ~np.isin(a.day, blocked)
                if not mature.any():
                    continue
                ctx = tuple(int(state[k][r]) for k in ("parent", "at45", "rule60", "rule75"))
                ctx = (ctx[0], ctx[1]%4, *ctx[2:])
                recent = np.unique(a.day[mature])[-5:]
                current, proxy, ids = [], [], {}
                for hist, name in zip(archives, past.dose.pi.WORLDS):
                    p, neighbors, recent_ref = hist.predict(date, blocked, query, ctx)
                    ids[name] = " ".join(f"{hist.day[i]}/{hist.member[i]}" for i in neighbors)
                    assert ids[name] == old.loc[(day[r], member[r]), name]
                    np.testing.assert_array_equal(recent, recent_ref)
                    vol = hist.off[mature, :, 0].mean(0)
                    table = hist.costs(ctx)
                    current.append(normalized(p[0][0], vol))
                    proxy.append(np.stack([normalized(table[:, hist.day == d].mean(1), vol) for d in recent]))
                now = np.stack(current, axis=1).reshape(27, 16)
                context = np.stack(proxy, axis=2).reshape(len(recent), 27, 16)
                picks = chooser(now, context)
                for name, label in picks.items():
                    output[name][r] = label
                records.append(dict(**keys, day=day[r], member=member[r], recent=" ".join(map(str, recent)), **ids, **picks))
            rr = np.arange(len(day))
            for method, labels in output.items():
                trace = paths[routes[labels, rr], rr]
                np.testing.assert_array_equal(past.features(trace[supported], steps), queries)
                if method == primary and (seed, stage, world) == (10, "fit", "raw"):
                    programs = np.asarray(past.control.PROGRAMS)[labels]
                    np.testing.assert_array_equal(trace, past.control.live(study, stage, world, info, programs))
                metrics.extend(past.budget.measures(trace, neutral, dict(**keys, method=method)))
            metrics.extend(shuffle_metrics(paths, neutral, routes, output[primary], dates, supported, keys))
            if pilot:
                return
    for name, rows in (("metrics", metrics), ("decisions", records)):
        pd.DataFrame(rows).to_csv(study.out/f"{name}.csv", index=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    np.testing.assert_allclose(forced_values(np.array([[2., 0.], [0., 1.]]), np.array([[[-1., 2.], [2., -1.]]])),
                               [.75, .5])
    if a.seed is not None:
        run(a.root, a.seed, a.pilot)
    else:
        for name in ("metrics", "decisions"):
            files = [a.root/PROJECT/f"s{s}"/f"{name}.csv" for s in range(10, 15)]
            pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files]).to_csv(HERE/f"{name}.csv", index=False)
