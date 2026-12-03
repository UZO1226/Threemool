"""Replay three frozen controllers on the fitted dates and reproduce development paths."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1126"))
import replay

prior, feedback = replay.prior, replay.feedback
FITS = (198, 1, 2, 3, 4, 5, 6)
RULES = (("B", 0), ("N", 25), ("L", 20))
OUT = Path(os.environ.get("E1129_OUT", prior.base.ROOT / "e1129"))


def simulate(fit, dates):
    env, floor, digest, controller, obs = prior.start(fit, dates, range(5), len(RULES))
    with np.load(prior.base.OUT / "calibration.npz") as z:
        reference = z["nh4"]
    with np.load(prior.OUT / "cutoffs.npz") as z:
        cutoffs = z["nh4"]
    shape = (len(RULES), len(dates) * 5)
    trace = np.empty((*shape, 95, 3))
    actions = np.zeros((*shape, 7), dtype=bool)
    at_floor = np.empty((*shape, 95), dtype=bool)
    for step in range(95):
        stage = step // 12
        if step % 12 == 0:
            use = np.zeros(shape, dtype=bool)
            if 1 <= stage <= 6:
                scores = prior.base.percentile(reference[stage-1], obs[:, 0]).reshape(shape)
                for i, (_, q) in enumerate(RULES[1:], 1):
                    use[i] = scores[i] <= cutoffs[prior.QUANTILES.index(q), stage-1]
                actions[:, :, stage] = use
        band = np.searchsorted(feedback.BINS, env.state[:, 0].astype(np.float32))
        bound = floor[band].reshape(shape)
        pred = controller.predict(feedback.features(env.state, env.x["exo"][:, step])).reshape(shape)
        nominal = np.clip(np.maximum(pred, bound), 0, 9000)
        command = nominal.copy()
        limited = np.maximum(.9 * nominal[1], np.clip(np.maximum(.9 * pred[1], bound[1]), 0, 9000))
        command[1] = np.where(use[1], limited, nominal[1])
        command[2] = np.where(use[2], bound[2], nominal[2])
        obs, _, _, _, info = env.step(feedback.park.air_to_action(command.ravel()))
        air = info["air"].reshape(shape)
        np.testing.assert_allclose(command, air, atol=1e-8, rtol=0)
        at_floor[:, :, step] = np.isclose(air, bound, atol=1e-8, rtol=0)
        trace[:, :, step] = np.stack([info["air"], env.state[:, 0], env.state[:, 2:].max(1)], axis=1).reshape(*shape, 3)
    assert np.isfinite(trace).all()
    return dict(day=dates, fit=fit, digest=digest, trace=trace, actions=actions,
                longest=replay.longest(at_floor), arm=[a for a, _ in RULES], q=[q for _, q in RULES])


def check_development(fit, smoke):
    for period in ("held", "dev_raw"):
        with np.load(replay.OUT / f"{period}_{fit}.npz") as ref:
            dates = ref["day"][:1] if smoke else ref["day"]
            observed = simulate(fit, dates)
            np.testing.assert_array_equal(observed["digest"], ref["digest"])
            assert ref["record_longest"].max() == 35
            for path, rules in [(prior.OUT, RULES[:2]), (replay.OUT, RULES)]:
                with np.load(path / f"{period}_{fit}.npz") as z:
                    indices = [np.flatnonzero((z["arm"] == arm) & (z["q"] == q) &
                                              ((arm == "B") | z["last"])).item() for arm, q in rules]
                    for field in ("trace", "actions"):
                        np.testing.assert_array_equal(observed[field][:len(rules)], z[field][indices, :len(dates)*5])
                    if path == replay.OUT:
                        on_floor = np.isclose(observed["trace"][..., 0], z["bound"][indices, :len(dates)*5], rtol=0, atol=1e-8)
                        np.testing.assert_array_equal(observed["longest"], replay.longest(on_floor))
        print(period, fit, len(dates), "paths and selections match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=int, choices=FITS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    check_development(args.fit, args.smoke)
    if not args.smoke:
        with np.load(prior.base.ROOT / "e1112/train.npz") as ref:
            dates = ref["day"]
        assert len(set(dates)) == len(dates) == 81
        data = simulate(args.fit, dates)
        OUT.mkdir(exist_ok=True, parents=True)
        temp = OUT / f"train_{args.fit}.part.npz"
        np.savez_compressed(temp, **data)
        temp.replace(OUT / f"train_{args.fit}.npz")
        print("train", args.fit, len(dates), "completed", flush=True)
