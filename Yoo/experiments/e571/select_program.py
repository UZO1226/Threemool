"""Choose a guarded feedback program from previously completed operating dates."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e570 import authority as control

dose, budget = control.dose, control.budget
PROJECT = "e571_historical_program_selection"
METHODS = ("local", "same_days", "recent")
ORDER = np.array(sorted(range(27), key=lambda p: (np.count_nonzero(control.PROGRAMS[p]), p)))


def features(trace, step):
    rows = np.arange(len(step))
    # The trace at step-1 is the state observed before the next command.
    now = trace[rows, step-1, 1:].astype(np.float32).astype(float)
    then = trace[rows, step-4, 1:].astype(np.float32).astype(float)
    air = trace[rows[:, None], step[:, None]-np.array([3, 2, 1]), 0].sum(1)*.25
    return np.column_stack((now, now-then, air))


def physical(trace):
    return np.stack([budget.physical(trace[..., :end, :]) for end in (95, 120)], axis=-2)


class Archive:
    def __init__(self, root, seed, world):
        folder = Path(f"s{seed}")/world
        records = []
        for src in sorted((root/"e422_frozen_flow_branches"/folder).glob("batch_*.npz")):
            with np.load(src) as old, np.load(root/"e506_third_delivery_history"/folder/src.name) as extra:
                day, member, code = (old[k] for k in ("day", "member", "code"))
                for k in ("day", "member", "code"):
                    np.testing.assert_array_equal(old[k], extra[k])
                rows = np.flatnonzero(code)
                if not len(rows):
                    continue
                step = 15 + 6*((code[rows]-1)//3)
                paths = np.empty((15, len(rows), 120, 3))
                np.testing.assert_array_equal(np.sort(np.r_[old["masks"], extra["masks"]]), np.arange(15))
                for f in (old, extra):
                    paths[f["masks"]] = f["paths"][:, rows]
                actions = old["actions"][:, rows]
                # Prefix 111 already has three high bits, so the last bit is forced low.
                assert np.isfinite(actions[:14, :, [0, 1, 4]]).all()
                assert np.isnan(actions[14, :, 4]).all()
                for col in (0, 1, 4):
                    actions[14, :, col] = paths[7, np.arange(len(rows)), step+2, 0]
                records.append((day[rows], member[rows], step, paths, actions, physical(old["neutral"][rows])))
        self.day, self.member, self.step, self.paths, self.actions, self.off = (
            np.concatenate(items, axis=axis) for items, axis in zip(zip(*records), (0, 0, 0, 1, 1, 0)))
        self.day = self.day.astype("datetime64[D]")
        assert len(set(zip(self.day, self.member))) == len(self.day)
        self.rows = np.arange(len(self.day))
        self.x = [features(self.paths[b], self.step) for b in (0, 1)]
        self.delta = physical(self.paths)-self.off

    @lru_cache(maxsize=128)
    def costs(self, ctx):
        data = [np.full(len(self.rows), v, dtype=int) for v in ctx]
        masks = [control.route(self.paths, self.actions, self.rows, self.step, data, p) for p in control.PROGRAMS]
        return self.delta[np.stack(masks), self.rows]

    def predict(self, date, blocked, query, ctx):
        eligible = self.rows[(self.day+1 < date) & ~np.isin(self.day, blocked)]
        if not len(eligible):
            return None
        x = self.x[ctx[1] % 2][eligible]
        scale = x.std(0)
        scale[scale < 1e-8] = 1.
        distance = np.square((x-query)/scale).sum(1)
        ordered = eligible[np.lexsort((self.member[eligible], self.day[eligible], distance))]
        dates, first = np.unique(self.day[ordered], return_index=True)
        near = ordered[np.sort(first)[:5]]
        near_days = self.day[near]
        recent_days = dates[-5:]
        costs = self.costs(ctx)
        def date_mean(days):
            groups = [eligible[self.day[eligible] == d] for d in days]
            return (np.mean([costs[:, g].mean(1) for g in groups], axis=0),
                    np.mean([self.off[g, :, 0].mean(0) for g in groups], axis=0))
        values = [(costs[:, near].mean(1), self.off[near, :, 0].mean(0)),
                  date_mean(near_days), date_mean(recent_days)]
        assert (self.day[near]+1 < date).all() and not np.isin(near_days, blocked).any()
        return values, near, recent_days


def select(predictions, method):
    costs, volumes = zip(*(p[0][method] for p in predictions))
    score = dose.policies.seq.cal.scores(np.stack(costs), np.stack(volumes))
    _, (best,) = dose.policies.fb.prior.direct.best_index(score[ORDER])
    return int(ORDER[best])


def run(root, seed, pilot):
    study = dose.pi.HistoricalStudy(seed, root/PROJECT)
    archives = [Archive(root, seed, world) for world in dose.pi.WORLDS]
    logs, metrics = [], []
    for stage in ("fit", "check"):
        for world in dose.pi.WORLDS:
            info = dose.program(root, f"s{seed}", stage, world)
            days, members, code, _, state, _, baseline = info
            dates = days.astype("datetime64[D]")
            blocked = np.unique(np.r_[dates-1, dates, dates+1])
            eligible = np.flatnonzero(state["neighbors"] > 0)
            starts = 15 + 6*((code[eligible]-1)//3)
            queries = features(baseline[eligible], starts)
            picks = {m: np.zeros(len(days), int) for m in ("keep", *METHODS)}
            for row, query in zip(eligible, queries):
                ctx = tuple(int(state[k][row]) for k in ("parent", "at45", "rule60", "rule75"))
                ctx = (ctx[0], ctx[1] % 4, *ctx[2:])
                preds = [a.predict(dates[row], blocked, query, ctx) for a in archives]
                sources = {}
                if all(p is not None for p in preds):
                    for j, name in enumerate(METHODS):
                        picks[name][row] = select(preds, j)
                    for hist, p, name in zip(archives, preds, dose.pi.WORLDS):
                        sources[name] = " ".join(f"{hist.day[n]}/{hist.member[n]}" for n in p[1])
                        sources[name+"_recent"] = " ".join(map(str, p[2]))
                logs.append(dict(seed=seed, stage=stage, world=world, day=days[row], member=members[row],
                                 **{m: picks[m][row] for m in METHODS}, **sources))
            with np.load(root/control.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                menu = f["routes"]
                for key, values in (("day", days), ("member", members)):
                    np.testing.assert_array_equal(f[key], values)
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                paths = f["paths"]
            with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as f:
                neutral = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
            rows = np.arange(len(days))
            for name, ids in picks.items():
                trace = paths[menu[ids, rows], rows]
                if name == "keep":
                    np.testing.assert_array_equal(trace, baseline)
                # Every candidate has the same observations when it is chosen.
                np.testing.assert_array_equal(features(trace[eligible], starts), queries)
                if name == "local" and (seed, stage, world) == (10, "fit", "raw"):
                    online = control.live(study, stage, world, info, np.array(control.PROGRAMS)[ids])
                    np.testing.assert_array_equal(trace, online)
                metrics.extend(budget.measures(trace, neutral, dict(seed=seed, stage=stage, world=world, method=name)))
            cost = physical(paths)
            shuffled = cost[menu[0], rows].copy()
            for date in np.unique(dates[eligible]):
                r = eligible[dates[eligible] == date]
                labels = picks["local"][r]
                shuffled[r] = cost[menu[labels[:, None], r], r].mean(0)
            off = physical(neutral)
            for j, end in enumerate((95, 120)):
                delta = (shuffled[:, j]-off[:, j]).mean(0)
                saving = -100*delta[0]/off[:, j, 0].mean()
                water = (delta[1:] <= np.array([0., 0., .05])+1e-9).all()
                metrics.append(dict(seed=seed, stage=stage, world=world, method="shuffle", end=end,
                                    saving=saving, water=water, half=water and saving >= .5-1e-9,
                                    **dict(zip(("air", "nh", "do", "mean_nh"), delta))))
            print(seed, stage, world, len(eligible), "observation histories verified", flush=True)
            if pilot:
                return
    for name, table in (("metrics", metrics), ("decisions", logs)):
        pd.DataFrame(table).to_csv(study.out/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed, args.pilot)
    else:
        for name in ("metrics", "decisions"):
            pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv")
                       for s in range(10, 15)]).to_csv(HERE/f"{name}.csv", index=False)
