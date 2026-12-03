"""Learn a two-leaf policy over programs using completed closed-loop operating days."""
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e571 import select_program as past
from e573 import availability
from e438.certificate import LIMIT, SCALE

control, dose = past.control, past.dose
direct = dose.policies.fb.prior.direct
PROJECT = "e574_guarded_program_stump"
METHODS = ("constant", "water_air", "guard", "joint")
FEATURES = ("nh", "max_do", "change_nh", "change_do", "volume", "guard_delta")


@dataclass(frozen=True)
class Rule:
    col: int
    threshold: float
    low: int
    high: int

    def predict(self, x):
        if self.col == -1:
            return np.full(len(x), self.low, int)
        return np.where(x[:, self.col] <= self.threshold, self.low, self.high)


def learning_data(hist, date, blocked, ctx):
    r = hist.rows[(hist.day+1 < date) & ~np.isin(hist.day, blocked)]
    if not len(r):
        return None
    days = hist.day[r]
    unique, inv, count = np.unique(days, return_inverse=True, return_counts=True)
    weights = 1/(len(unique)*count[inv])
    bit = ctx[1] % 2
    lo, hi, base = hist.actions[bit+1, r][:, [0,1,4]].T
    x = np.column_stack((hist.x[bit][r], (hi-base)+(lo-base)))
    # Each day has equal weight; costs and volumes refer to the same population.
    volume = (weights[:, None]*hist.off[r, :, 0]).sum(0)
    cost = hist.costs(ctx)[past.ORDER][:, r].swapaxes(0, 1).copy()
    cost[..., 0] *= 100/volume
    return days, x, ((cost-LIMIT)/SCALE)*weights[:, None, None, None]


def learn(samples):
    if any(s is None for s in samples):
        return {name: Rule(-1, 0., 0, 0) for name in METHODS}
    total = [s[2].sum(0) for s in samples]
    best, (a,) = direct.best_index(np.concatenate(total, axis=1))
    constant = Rule(-1, 0., int(past.ORDER[a]), int(past.ORDER[a]))
    rules = {m: (best, constant) for m in METHODS}
    for col in range(len(FEATURES)):
        values = np.concatenate([s[1][:, col] for s in samples])
        thresholds = np.quantile(values, [.25, .5, .75])
        if col == 5:
            thresholds = np.r_[thresholds, np.nextafter(0., -np.inf), 0.]
        for split in np.unique(thresholds):
            masks = [s[1][:, col] <= split for s in samples]
            if any(min(len(np.unique(days[m])),len(np.unique(days[~m]))) < 2
                   for (days, _, _), m in zip(samples, masks)):
                continue
            both = []
            for (_, _, cost), full, m in zip(samples, total, masks):
                left = cost[m].sum(0)
                both.append(left[:, None] + (full-left)[None, :])
            score, (i, j) = direct.best_index(np.concatenate(both, axis=-2))
            rule = Rule(col, float(split), int(past.ORDER[i]), int(past.ORDER[j]))
            for method in (("guard" if col == 5 else "water_air"), "joint"):
                if score < rules[method][0]:
                    rules[method] = score, rule
    inverse = np.argsort(past.ORDER)
    for score, rule in rules.values():
        sides = [cost[np.arange(len(x)), inverse[rule.predict(x)]].sum(0) for _, x, cost in samples]
        observed = direct.scores(np.concatenate(sides, axis=0))
        np.testing.assert_allclose(observed, score, rtol=0, atol=2e-10)
    return {name: r for name, (_, r) in rules.items()}


def run(root, seed, pilot):
    source = f"s{seed}"
    study = dose.pi.HistoricalStudy(seed, root/PROJECT)
    archives = [past.Archive(root, seed, w) for w in dose.pi.WORLDS]
    logs, measurements = [], []
    for stage in ("fit", "check"):
        dates = np.array(study.dates[stage], dtype="datetime64[D]")
        blocked = np.unique(np.r_[dates-1, dates, dates+1])

        @lru_cache(maxsize=None)
        def fit(date, ctx):
            samples = [learning_data(hist, date, blocked, ctx) for hist in archives]
            used = np.unique(np.concatenate([s[0] for s in samples if s is not None])) if any(s is not None for s in samples) else []
            assert all(d+1 < date and d not in blocked for d in used)
            return learn(samples), len(used), str(max(used)) if len(used) else ""

        for world in dose.pi.WORLDS:
            info = dose.program(root, source, stage, world)
            day, members, code, _, state, _, original = info
            rows = np.flatnonzero(state["neighbors"] > 0)
            starts = 15 + 6*((code[rows]-1)//3)
            with np.load(root/"e541_feedback_magnitude"/source/f"{stage}_{world}_full.npz") as f:
                base, target, candidate = f["audit"][rows, starts].T
            allowed = dose.pi.inside(candidate-base, dose.pi.limits(base, target, "both")-base)
            gap = np.where(allowed, candidate-base, 0.)
            np.testing.assert_array_equal(np.sign(gap), availability.directions(root, seed, stage, world)[rows])
            observations = np.column_stack((past.features(original[rows], starts), gap))
            picked = {name: np.zeros(len(day), int) for name in ("keep", *METHODS)}
            for r, x in zip(rows, observations):
                ctx = tuple(int(state[k][r]) for k in ("parent","at45","rule60","rule75"))
                ctx = ctx[0], ctx[1]%4, ctx[2], ctx[3]
                rules, count, latest = fit(np.datetime64(day[r], "D"), ctx)
                for name, rule in rules.items():
                    label = rule.predict(x[None])[0]
                    picked[name][r] = label
                    logs.append(dict(seed=seed, stage=stage, world=world, method=name, day=day[r], member=members[r],
                                     days=count, latest=latest, field=rule.col, threshold=rule.threshold,
                                     low=rule.low, high=rule.high, program=label, **dict(zip(FEATURES,x))))
            case = availability.grouped.load_run(root, seed, stage, world)
            rr = np.arange(len(day))
            for name, ids in picked.items():
                trace = case[3][case[2][ids, rr], rr]
                np.testing.assert_array_equal(past.features(trace[rows], starts), observations[:, :5])
                if name == "keep":
                    np.testing.assert_array_equal(trace, original)
                if name == "joint" and (seed,stage,world) == (10,"fit","raw"):
                    np.testing.assert_array_equal(trace, control.live(study,stage,world,info,np.asarray(control.PROGRAMS)[ids]))
                measurements.extend(control.budget.measures(trace,case[4],dict(seed=seed,stage=stage,world=world,method=name)))
            print(seed, stage, world, "learned costs and physical histories verified", flush=True)
            if pilot:
                return
    for name, data in (("metrics",measurements), ("decisions",logs)):
        pd.DataFrame(data).to_csv(study.out/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed, args.pilot)
    else:
        for name in ("metrics","decisions"):
            files = [args.root/PROJECT/f"s{i}"/f"{name}.csv" for i in range(10,15)]
            pd.concat([pd.read_csv(f) for f in files]).to_csv(HERE/f"{name}.csv", index=False)
