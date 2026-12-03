"""Choose guarded continuations using prices fitted on completed historical days."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e571 import select_program as past
from e572 import grouped

METHODS = ("water", "equal", "priced")
SCALE = np.array([.5, 15., 15., .05])
TARGET = np.array([-.5, 0., 0., .05])


def prices(cost):
    rows, masks, width = cost.shape
    assignment = csr_matrix((np.ones(rows*masks), (np.arange(rows*masks), np.repeat(np.arange(rows), masks))),
                            shape=(rows*masks, rows))
    constraints = hstack((-csr_matrix(cost.reshape(-1, width)), assignment), format="csr")
    solution = linprog(np.r_[np.zeros(width), -np.ones(rows)/rows], A_ub=constraints,
                       b_ub=np.zeros(rows*masks), A_eq=np.r_[np.ones(width), np.zeros(rows)][None],
                       b_eq=[1.], bounds=[(0., None)]*width + [(None, None)]*rows, method="highs")
    assert solution.success, solution.message
    weights = solution.x[:width]
    probability = -rows*solution.ineqlin.marginals.reshape(rows, masks)
    np.testing.assert_allclose(probability.sum(1), 1., atol=1e-6, rtol=0)
    assert probability.min() >= -1e-7 and weights.min() >= -1e-8
    expected = (cost*probability[:, :, None]).sum(1).mean(0)
    np.testing.assert_allclose([expected.max(), (cost @ weights).min(1).mean()], -solution.fun, atol=1e-6, rtol=0)
    return weights


def menu(parent, first):
    return np.array([m for m in range(15) if m%2 == first and (m^parent).bit_count() <= 2 and m.bit_count() <= 3])


class History:
    def __init__(self, root, seed):
        self.archives = [past.Archive(root, seed, world) for world in past.dose.pi.WORLDS]
        a, b = self.archives
        for key in ("day", "member"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        self.day, self.member = a.day, a.member
        self.features = [{(prefix, slot): past.features(h.paths[prefix], h.step+slot-1)
                          for slot in (1, 2, 3) for prefix in range(1 << slot)} for h in self.archives]

    def mature(self, date, blocked):
        return np.flatnonzero((self.day+1 < date) & ~np.isin(self.day, blocked))

    def normalized(self, rows):
        result = []
        for archive in self.archives:
            delta = archive.delta[:, rows].copy()
            delta[..., 0] *= 100/archive.off[rows, :, 0].mean(0)
            result.append((delta-TARGET)/SCALE)
        return np.stack(result, axis=2)  # mask, historical row, model, endpoint, quantity

    def predict(self, rows, cost, query, slot, prefix):
        near, predicted = [], []
        for i, features in enumerate(self.features):
            x = features[prefix, slot][rows]
            scale = x.std(0)
            scale[scale < 1e-8] = 1
            distance = np.square((x-query)/scale).sum(1)
            order = np.lexsort((self.member[rows], self.day[rows], distance))
            _, first = np.unique(self.day[rows[order]], return_index=True)
            ids = order[np.sort(first)[:5]]
            near.append(rows[ids])
            predicted.append(cost[:, ids, i].mean(1))
        return np.stack(predicted, axis=1), near


def select(predicted, masks, parent, weights, method):
    data = predicted[masks]
    worst_air = data[..., 0].max(axis=(1, 2)).round(8)
    if method == "water":
        score = np.maximum(0, data[..., 1:].max(axis=(1, 2, 3)))
    else:
        flat = data.reshape(len(masks), -1)
        score = flat @ weights if method == "priced" else flat.mean(1)
    distance = [(int(m)^parent).bit_count() for m in masks]
    return masks[np.lexsort((masks, distance, worst_air, score.round(9)))[0]]


def run(root, seed, pilot):
    history = History(root, seed)
    metrics, decisions, fits = [], [], []
    for stage in ("fit", "check"):
        contexts = {}
        for world in past.dose.pi.WORLDS:
            info = past.dose.program(root, f"s{seed}", stage, world)
            days, members, codes, _, state, original, _ = info
            other_days, other_members, _, paths, neutral, _ = grouped.load_run(root, seed, stage, world)
            np.testing.assert_array_equal(other_days, days)
            np.testing.assert_array_equal(other_members, members)
            dates = days.astype("datetime64[D]")
            blocked = np.unique(np.r_[dates-1, dates, dates+1])
            output = {m: original.copy() for m in METHODS}
            for date in np.unique(dates):
                rows = history.mature(date, blocked)
                if not len(rows):
                    continue
                cost = history.normalized(rows)
                assert not np.isin(history.day[rows], blocked).any() and history.day[rows].max()+1 < date
                for r in np.flatnonzero((dates == date) & (state["neighbors"] > 0)):
                    first = int(state["at45"][r])%2
                    parent = int(state["parent"][r])
                    options = menu(parent, first)
                    ctx = (date, parent, first)
                    if ctx not in contexts:
                        weights = prices(cost[options].swapaxes(0, 1).reshape(len(rows), len(options), 16))
                        contexts[ctx] = weights
                        fits.append(dict(seed=seed, stage=stage, day=str(date), parent=parent, first=first,
                                         donors=len(rows), last_day=str(history.day[rows].max()),
                                         **{f"w{i}": v for i, v in enumerate(weights)}))
                    prefix = {m: first for m in METHODS}
                    for slot in (1, 2, 3):
                        t = 15+6*((codes[r]-1)//3)+slot-1
                        forecasts = {}
                        for p in set(prefix.values()):
                            query = past.features(paths[p, r:r+1], np.array([t]))[0]
                            forecasts[p] = history.predict(rows, cost, query, slot, p)
                        for method in METHODS:
                            p = prefix[method]
                            predicted, neighbors = forecasts[p]
                            mask = select(predicted, options[options%(1 << slot) == p], parent, contexts[ctx], method)
                            prefix[method] = mask%(2 << slot)
                            decisions.append(dict(seed=seed, stage=stage, world=world, day=days[r], member=members[r],
                                                  method=method, slot=slot, prefix=p, plan=mask,
                                                  donors="|".join(",".join(f"{history.day[n]}/{history.member[n]}" for n in ids)
                                                                  for ids in neighbors)))
                    for method in METHODS:
                        output[method][r] = prefix[method]
            for method, masks in output.items():
                trace = paths[masks, np.arange(len(days))]
                if seed == 10 and stage == "fit" and world == "raw":
                    study = past.dose.pi.HistoricalStudy(seed, root/"e583_period_prices")
                    def replay(t, slot, rows, picks, obs, base, candidate, accepted):
                        reached = picks[rows] % (1 << slot)
                        np.testing.assert_array_equal(reached, masks[rows] % (1 << slot))
                        observed = past.dose.policies.fb.water(obs[rows])
                        np.testing.assert_array_equal(observed, paths[reached, rows, t-1, 1:].astype(np.float32))
                        return (masks[rows] >> slot) & 1
                    live = past.control.live(study, stage, world, info, past.control.PROGRAMS[0], select_bit=replay)
                    np.testing.assert_array_equal(trace, live)
                metrics.extend(past.budget.measures(trace, neutral, dict(seed=seed, stage=stage, world=world, method=method)))
            if pilot:
                return
    dest = root/"e583_period_prices"/f"s{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    for name, records in (("decisions", decisions), ("metrics", metrics), ("weights", fits)):
        pd.DataFrame(records).to_csv(dest/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    probe = np.array([[[1., 0.], [0., 1.]]])
    np.testing.assert_allclose(prices(probe), [.5, .5])
    if args.seed is not None:
        run(args.root, args.seed, args.pilot)
    else:
        for name in ("metrics", "decisions", "weights"):
            files = [args.root/"e583_period_prices"/f"s{s}"/f"{name}.csv" for s in range(10, 15)]
            pd.concat([pd.read_csv(f) for f in files]).to_csv(HERE/f"{name}.csv", index=False)
