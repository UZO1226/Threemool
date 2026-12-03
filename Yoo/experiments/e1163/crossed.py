"""Transfer archived cut flags between two allocation schedules."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1137"))
import worlds

ROOT = worlds.ROOT
OUT = Path(os.environ.get("E1163_OUT", ROOT / "e1163"))
MODES = ("recorded", "clock")
ARMS = ("F", "H")


def run(fit):
    _, _, source, floor = worlds.REF.T.base.world("raw")
    source.dyn, digest = worlds.replay.dynamics(source, fit)
    feedback = joblib.load(ROOT / "e225/feedback.joblib")
    with np.load(ROOT / f"e1137/fit_{fit}.npz") as data:
        assert data["digest"].item() == digest
        days = data["day"]
        modes = list(data["world"])
        idx = [modes.index(mode) for mode in MODES]
        labels = list(zip(data["arm"], data["setting"]))
        policies = [labels.index(pair) for pair in [("B", 0), ("F", 20), ("H", 20)]]
        flags = data["actions"][idx][:, policies]
        diagonal = data["trace"][idx][:, policies]
        fractions = data["frac"][idx]
    episodes = [(d, m) for d in days for m in range(5)]
    assert flags.shape == (2, 3, len(episodes), 7) and not flags[..., 0].any()
    assert not flags[:, 0].any()
    paths = []
    for w, mode in enumerate(MODES):
        env = worlds.environment(source, mode, days, fractions[1, 0])
        np.testing.assert_array_equal([env.day_data[d]["frac"] for d in days], fractions[w])
        # Neutral, F recorded, F clock, H recorded, H clock.
        cuts = np.stack([flags[0, 0], flags[0, 1], flags[1, 1], flags[0, 2], flags[1, 2]])
        env.reset(episodes * len(cuts))
        trace = np.empty((len(cuts), len(episodes), 95, 3))
        for t in range(95):
            scale = np.where(cuts[:, :, t // 12].ravel(), .9, 1.) if t < 84 else 1.
            _, values = worlds.REF.T.p.advance(env, feedback, scale, floor)
            trace[:, :, t] = values.reshape(len(cuts), len(episodes), 3)
        assert np.isfinite(trace).all()
        np.testing.assert_array_equal(trace[[0, 1+w, 3+w]], diagonal[w])
        paths.append(trace)
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = OUT / f"fit_{fit}.part.npz"
    np.savez_compressed(tmp, trace=paths, day=days, fit=fit, digest=digest, world=MODES,
                        schedule=("B", "F_recorded", "F_clock", "H_recorded", "H_clock"))
    tmp.replace(OUT / f"fit_{fit}.npz")
    print(fit, "neutral and native F/H trajectories reproduced in both worlds", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
