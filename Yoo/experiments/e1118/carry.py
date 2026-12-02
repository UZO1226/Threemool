"""Replay registered commands and carry the process state across one midnight."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1116"))
import feedback as prior

OUT = prior.ROOT / "e1118"
RULES = [(0, "000000")] + [(q, rule) for q in (25, 50)
                              for rule in ("NNNNNN", "NNNNN0", "FFFFFF", "FFFFF0")]


def replay(fit, condition, smoke):
    _, _, daily, floor = prior.T.base.world("raw")
    dynamics, digest = prior.load_dynamics(daily, fit)
    controller = joblib.load(prior.ROOT / "e225/feedback.joblib")
    with np.load(prior.ROOT / f"e1117/{condition}_{fit}.npz") as z:
        assert digest == z["digest"].item()
        dates = z["day"]
        first = np.flatnonzero(np.diff(dates.astype("datetime64[D]")) == np.timedelta64(1, "D"))
        if smoke:
            first = first[:2]
        pair_data = {}
        for i in first:
            a, b = (daily.day_data[d] for d in dates[i:i + 2])
            pair_data[dates[i]] = {key: np.concatenate([a[key], b[key]]) for key in a}
            # sin and cos identify the recorded quarter-hour at both ends of the bridge.
            angle = 2 * np.pi * (12 + 15 * np.arange(192)) / 1440
            np.testing.assert_allclose(pair_data[dates[i]]["exo"][:, 2:4],
                                       np.column_stack([np.sin(angle), np.cos(angle)]), atol=1e-6)
        env = type(daily)(pair_data, dynamics)
        assert env.T == 191
        episodes = [(dates[i], m) for i in first for m in range(5)]
        n, k = len(episodes), len(RULES)
        env.reset(episodes * k)
        labels = list(zip(z["q"], z["rule"]))
        rows = [labels.index(key) for key in RULES]
        first_rows = (5 * first[:, None] + np.arange(5)).ravel()
        actions = z["actions"][rows][:, first_rows]
        old_trace = z["trace"]
        reference = old_trace[rows][:, first_rows]
        restart = old_trace[labels.index(RULES[0]), first_rows + 5]
    trace = np.empty((k, n, env.T, 3))
    for t in range(env.T):
        scale = np.where(actions[:, :, t // 12].ravel(), .9, 1.) if t < 84 else 1.
        _, reading = prior.T.p.advance(env, controller, scale, floor)
        trace[:, :, t] = reading.reshape(k, n, 3)
    np.testing.assert_array_equal(trace[:, :, :95], reference)
    assert np.isfinite(trace).all() and env.t == 191
    if not smoke:
        OUT.mkdir(exist_ok=True)
        temp = OUT / f"{condition}_{fit}.part.npz"
        np.savez_compressed(temp, first=dates[first], second=dates[first + 1], fit=fit,
                            member=np.arange(5), digest=digest, q=[q for q, _ in RULES],
                            rule=[s for _, s in RULES], trace=trace, restart=restart)
        temp.replace(OUT / f"{condition}_{fit}.npz")
    print(condition, fit, len(first), "pairs complete", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("fit", choices=prior.FITS, type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for condition in prior.CONDITIONS:
        replay(args.fit, condition, args.smoke)
