"""Choose a shared daily FCSRL controller using predicted paired action effects."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

exp = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(exp / "e270"))
from load_adjustment import features, load_days
from daily_policy import COLS, WORLDS, library, read_paths
sys.path.insert(0, str(exp / "e255"))
from portfolio import contrast, solve


def today_rule(estimated):
    # Dimensions are day, policy, process, outcome. The original policy occupies index zero.
    eligible = (estimated[:, :, :, 1:] <= 1e-7).all(axis=(2, 3))
    gains = np.where(eligible, (-estimated[:, :, :, 0]).min(axis=2), -np.inf)
    assert (gains[:, 0] == 0).all()
    return (gains >= gains.max(axis=1, keepdims=True) - 1e-7).argmax(axis=1)


def predict_effect(train_x, effects, values):
    mean, sd = train_x.mean(axis=0), train_x.std(axis=0, ddof=1)
    sd[sd == 0] = 1.
    x = (train_x - mean) / sd
    response = effects.reshape(len(x), -1)
    model = Ridge(alpha=3).fit(x, response)
    coefficients = np.linalg.solve(x.T @ x + 3*np.eye(x.shape[1]), x.T @ (response - response.mean(axis=0)))
    np.testing.assert_allclose(model.coef_.T, coefficients, atol=1e-8, rtol=1e-9)
    z = np.clip((values - mean)/sd, x.min(axis=0), x.max(axis=0))
    result = model.predict(z).reshape(len(z), *effects.shape[1:])
    np.testing.assert_array_equal(result[:, 0], np.zeros_like(result[:, 0]))
    return result


def process_tables(paths, period):
    return np.stack([paths[period, world].mean(axis=1) for world in WORLDS], axis=2)


def stage_one(root, out):
    rows, schedules = [], []
    old = pd.read_csv(root/"e270_load/oracle.csv").set_index(["seed", "period", "world"])
    for seed in range(10, 15):
        names, paths = library(root, seed)
        for period in ("early", "late"):
            v = process_tables(paths, period)[20:]
            dates, _ = read_paths(root/f"e264_head/s{seed}", period, "raw", np.zeros(3))
            for mode, varying in (("fixed_mix", False), ("daily_oracle", True)):
                w = solve(v, varying, reference=0)
                gain, delta = contrast(v, w, reference=0)
                for i, world in enumerate(WORLDS):
                    assert gain[i] <= old.loc[(seed,period,world)].upper_pct + 1e-6
                    rows.append(dict(seed=seed, period=period, world=world, mode=mode,
                                     saving_pct=gain[i], **dict(zip(COLS, delta[i]))))
                for day, vector in zip(dates[20:], w):
                    for name, value in zip(names, vector):
                        if value > 0:
                            schedules.append(dict(seed=seed, period=period, mode=mode, day=day,
                                                  head=name, weight=value))
    bound = pd.DataFrame(rows)
    bound.to_csv(out/"oracle.csv", index=False)
    pd.DataFrame(schedules).to_csv(out/"oracle_choices.csv", index=False)
    possible = bound.query("mode == 'daily_oracle'").groupby("seed").saving_pct.min() >= .5 - 1e-8
    print("Common daily schedule passes both periods in", possible.sum(), "seeds", flush=True)
    return possible.sum() >= 4


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    if not stage_one(root, out):
        return
    p = root/"e139/main"
    _, rec1 = load_days(p/"prefix108/prepared/data.pkl")
    _, rec2 = load_days(p/"prefix148/prepared/data.pkl")
    records = {**rec2, **rec1}
    scores, policies = [], []
    for seed in range(10, 15):
        names, paths = library(root, seed)
        base = root / f"e264_head/s{seed}"
        dates, _ = read_paths(base, "check", "raw", np.zeros(3))
        x = features(dates, records)
        hist = process_tables(paths, "check")
        contrasts = hist - hist[:, :1]
        for period in ("early", "late"):
            dates2, _ = read_paths(base, period, "raw", np.zeros(3))
            assert max(dates) < min(dates2)
            obs = features(dates2, records)
            value = process_tables(paths, period)[20:]
            for mode, observed in (("current", obs), ("constant", np.broadcast_to(x.mean(0), obs.shape)),
                                   ("previous", np.vstack([x.mean(0), obs[:-1]]))):
                effect = predict_effect(x, contrasts, observed)
                ids = today_rule(effect)[20:]
                if mode == "constant":
                    assert np.unique(ids).size == 1
                weight = np.eye(len(names))[ids]
                gain, delta = contrast(value, weight, reference=0)
                manual = (value[np.arange(len(ids)), ids] - value[:, 0]).mean(axis=0)
                np.testing.assert_allclose(delta, manual, atol=1e-8, rtol=0)
                for i, world in enumerate(WORLDS):
                    scores.append(dict(seed=seed, period=period, world=world, mode=mode, saving_pct=gain[i],
                                       **dict(zip(COLS, delta[i])), passed=gain[i] >= .5 and max(delta[i, 1:]) <= 1e-7))
                for day, a in zip(dates2[20:], ids):
                    policies.append(dict(seed=seed, period=period, mode=mode, day=day, head=names[a]))
    m = pd.DataFrame(scores)
    m.to_csv(out/"metrics.csv", index=False)
    pd.DataFrame(policies).to_csv(out/"choices.csv", index=False)
    verdict = m.groupby(["seed", "mode"]).passed.all().unstack()
    verdict.to_csv(out/"verdict.csv")
    print(verdict)


def verify():
    rng = np.random.default_rng(271)
    v = rng.uniform(1, 5, (3, 3, 2, 3))
    best = 0.
    for ids in product(range(3), repeat=3):
        gain, d = contrast(v, np.eye(3)[list(ids)], reference=0)
        if (d[:, 1:] <= 1e-9).all():
            best = max(best, min(gain))
    weights = solve(v, True, reference=0)
    np.testing.assert_allclose(min(contrast(v, weights, reference=0)[0]), best)
    old = np.roll(v, 2, axis=1)
    np.testing.assert_allclose(min(contrast(old, solve(old, True))[0]), best)
    x = rng.normal(size=(12, 4))
    eff = np.zeros((12, 2, 2, 3))
    eff[:, 1] = x[:, 0, None, None]
    predicted = predict_effect(x, eff, np.vstack([x.mean(0), x.min(0)-100, x.min(0)]))
    np.testing.assert_allclose(predicted[0], eff.mean(0), atol=1e-8)
    np.testing.assert_array_equal(predicted[1], predicted[2])
    t = np.zeros((2, 2, 2, 3))
    t[:, 1, :, 0] = -1
    t[1, 1, 1, 2] = .1
    np.testing.assert_array_equal(today_rule(t), [1, 0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify()
    run(args.root, args.out)
