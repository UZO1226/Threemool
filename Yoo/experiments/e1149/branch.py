"""Branch a paired air reduction and its control from one recorded observation."""
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1135"))
import masked
base = masked.base
RAW = Path(os.getenv("E1149_OUT", base.ROOT / "e1149"))
EVAL = tuple(range(113101, 113109))
TIMES = tuple(range(12, 73, 12))


def initialize(env, step):
    env.t = step
    env.state = env.x["state"][:, step].copy()
    env.prev_air = env.x["air"][:, step-1].copy()
    env.prev_zone = env.x["zone"][:, step-1].copy()
    np.testing.assert_allclose(env.prev_air, env.prev_zone.sum(1), atol=1e-5)
    np.testing.assert_array_equal(env.obs()[:, :5], env.state.astype(np.float32))


def run(fit):
    env, floor, controller = base.setup()
    calendar = masked.Calendar(env)
    evaluation = fit in EVAL
    loader = base.previous.dynamics if evaluation else base.REF.load_dynamics
    model, digest = loader(env, fit)
    members = np.arange(5 if evaluation else 4)
    env.reset([(day, m) for day in calendar.days for m in members])
    ids = np.arange(len(env.state))
    with np.load(base.ROOT / "e1147/predictions.npz") as src:
        np.testing.assert_array_equal(src["day"], calendar.days)
        shares = src["forest"]
    stages = []
    for j, step in enumerate(TIMES):
        initialize(env, step)
        branches = [env]
        if not evaluation:
            persistent = masked.prepare_branch(env, ids, "persist", calendar)
            forest = base.scenario(persistent, ids)
            forest.x["frac"][:, step:step+12] = shares[:, j].repeat(len(members), axis=0)
            branches = [persistent, forest]
        # e1134 returns five times the daily concentration difference.
        stages.append([base.forecast(b, ids, [model], controller, floor)[1] / 5
                       for b in branches])
    values = np.array(stages).reshape(6, len(branches), 81, len(members))
    assert np.isfinite(values).all()
    RAW.mkdir(exist_ok=True, parents=True)
    tmp = RAW / f"fit_{fit}.part.npz"
    np.savez_compressed(tmp, values=values, day=calendar.days, member=members,
                        digest=digest, modes=["target"] if evaluation else ["last","forest"])
    tmp.replace(RAW / f"fit_{fit}.npz")
    print(f"fit {fit} completed", flush=True)


if __name__ == "__main__":
    fit = int(sys.argv[1])
    if fit not in base.OLD + EVAL:
        raise ValueError(fit)
    run(fit)
