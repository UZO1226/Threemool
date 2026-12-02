"""Replay each mixed rule using its own post-action observations."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1116"))
import feedback as prior

OUT = prior.ROOT / "e1117"
ARMS = {"N": "nh4", "H": "head", "F": "feasibility"}
PATTERNS = ("NNNNNN", "HHHHHH", "FFFFFF", "NFFFFF", "FNNNNN")
RULES = [(0, "000000")] + [
    (q, pattern if last else pattern[:-1] + "0")
    for q in (25, 50) for pattern in PATTERNS for last in (True, False)
]


def simulate(fit, model_bank, cond, calibration, smoke):
    _, _, env, floor = prior.T.base.world("raw")
    env.dyn, digest = prior.load_dynamics(env, fit)
    controller = joblib.load(prior.ROOT / "e225/feedback.joblib")
    with np.load(prior.SOURCE / f"{cond}.npz") as archive:
        dates = archive["day"][:2] if smoke else archive["day"]
    assert not set(dates) & set(calibration["day"])
    episodes = [(d, m) for d in dates for m in range(5)]
    n, k = len(episodes), len(RULES)
    obs = env.reset(episodes * k)
    history = [obs[:, 0].copy() for _ in range(4)]
    actions = np.zeros((k, n, 7), dtype=bool)
    trace = np.empty((k, n, 95, 3))
    for stage in range(7):
        if stage:
            state = np.column_stack([obs, obs[:, 0] - history[-1],
                                     obs[:, 0] - history[0]]).reshape(k, n, 13)
            for letter, arm in ARMS.items():
                rows = [i for i, (_, rule) in enumerate(RULES) if rule[stage - 1] == letter]
                if not rows:
                    continue
                batch = state[rows].reshape(-1, 13)
                signal = None if letter == "N" else prior.signals(model_bank[arm], batch)
                scores = prior.decision_score(arm, batch, signal, calibration, stage - 1)
                for row, score in zip(rows, scores.reshape(len(rows), n)):
                    q, _ = RULES[row]
                    index = prior.RULES.index((arm, q / 100))
                    actions[row, :, stage] = score <= calibration["cutoffs"][index, stage - 1]
        for t in range(stage * 12, 95 if stage == 6 else (stage + 1) * 12):
            scale = np.where(actions[:, :, stage].ravel(), .9, 1.) if t < 84 else 1.
            history = [*history[1:], obs[:, 0].copy()]
            obs, reading = prior.T.p.advance(env, controller, scale, floor)
            trace[:, :, t] = reading.reshape(k, n, 3)
    with np.load(prior.OUT / f"{cond}_{fit}.npz") as old:
        assert old["digest"].item() == digest
        old_actions, old_trace = old["actions"], old["trace"]
        for row, (q, rule) in enumerate(RULES):
            if len(set(rule)) == 1:
                ref = 0 if q == 0 else 13 + prior.RULES.index((ARMS[rule[0]], q / 100))
                np.testing.assert_array_equal(actions[row], old_actions[ref, :n])
                np.testing.assert_array_equal(trace[row], old_trace[ref, :n])
    assert np.isfinite(trace).all()
    if not smoke:
        OUT.mkdir(exist_ok=True)
        temp = OUT / f"{cond}_{fit}.part.npz"
        np.savez_compressed(temp, day=dates, member=np.arange(5), digest=digest, fit=fit,
                            rule=[rule for _, rule in RULES], q=[q for q, _ in RULES],
                            actions=actions, trace=trace)
        temp.replace(OUT / f"{cond}_{fit}.npz")
    print(cond, fit, n, "ok", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("fit", type=int, choices=prior.FITS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with np.load(prior.OUT / "calibration.npz") as z:
        reference = dict(z)
    models = prior.bank()
    for condition in prior.CONDITIONS:
        simulate(args.fit, models, condition, reference, args.smoke)
