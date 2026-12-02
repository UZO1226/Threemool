"""Paired finite input perturbations in the native DARROW simulator."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1116"))
import feedback as prior
sys.path.insert(0, str(HERE.parent / "e241"))
import branches

OUT = prior.ROOT / "e1119"
ARMS = ("neutral", "copy", "small_feedback", "small_replay", "large_feedback",
        "large_replay", "small_guarded", "window_guarded")
START = 36


def replay(fit, cond, smoke):
    _, _, env, floor = prior.T.base.world("raw")
    env.dyn, digest = prior.load_dynamics(env, fit)
    controller = joblib.load(prior.ROOT / "e225/feedback.joblib")
    with np.load(prior.OUT / f"{cond}_{fit}.npz") as old:
        days = old["day"][:2] if smoke else old["day"]
        n = len(days) * 5
        assert digest == old["digest"].item()
        reference = old["trace"][[0, 3], :n]
    env.reset([(d, m) for d in days for m in range(5)] * len(ARMS))
    trace = np.empty((len(ARMS), n, 95, 3))
    for t in range(95):
        scale = np.ones((len(ARMS), n))
        if t == START:
            scale[6] = .999
        if START <= t < START + 12:
            scale[7] = .9
        flow = branches.cp.it.limited(controller, env.state, env.x["exo"][:, t],
                                       scale.ravel(), floor).reshape(len(ARMS), n)
        if t == START:
            flow[2:4] = .999 * flow[0]
            flow[4:6] = .9 * flow[0]
        elif t > START:
            flow[[3, 5]] = flow[0]
        _, _, _, _, info = env.step(branches.base.f.park.air_to_action(flow.ravel()))
        trace[:, :, t] = np.column_stack([info["air"], env.state[:, 0],
                                          env.state[:, 2:].max(1)]).reshape(len(ARMS), n, 3)
    np.testing.assert_array_equal(trace[[0, 7]], reference)
    np.testing.assert_array_equal(trace[1], trace[0])
    for row in trace:
        np.testing.assert_array_equal(row[:, :START], trace[0, :, :START])
    for row, factor in ((3, .999), (5, .9)):
        np.testing.assert_array_equal(trace[row, :, START], trace[row - 1, :, START])
        np.testing.assert_allclose(trace[row, :, START, 0], factor * trace[0, :, START, 0], atol=3e-12, rtol=0)
        np.testing.assert_array_equal(trace[row, :, START+1:, 0], trace[0, :, START+1:, 0])
    if fit == 0:
        with np.load(prior.ROOT / f"e1113/{cond}_0.npz") as old:
            np.testing.assert_array_equal(trace[7, :, :, 1] - trace[0, :, :, 1], old["trace"][:n, 3])
        with np.load(prior.ROOT / f"e1115/{cond}_0.npz") as old:
            np.testing.assert_array_equal(trace[7, :, START:, 0], old["air"][0, :n, 3, START:])
    assert np.isfinite(trace).all()
    if not smoke:
        OUT.mkdir(exist_ok=True)
        partial = OUT / f"{cond}_{fit}.part.npz"
        np.savez_compressed(partial, day=days, member=np.arange(5), fit=fit, digest=digest,
                            arm=ARMS, start=START, trace=trace)
        partial.replace(OUT / f"{cond}_{fit}.npz")
    print(cond, fit, n, "paired responses verified", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("fit", type=int, choices=prior.FITS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for condition in prior.CONDITIONS:
        replay(args.fit, condition, args.smoke)
