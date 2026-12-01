"""Replay the seven three-hour planner choices with tied half-block commands."""
from representation_trial import OUT, base
import joblib
import numpy as np
import sys


def plan(levels):
    train, _, env, floor = base.world("raw")
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    eps = [(day, m) for day in train for m in range(4)]
    src = [train[max(i-1, 0)] for i in range(len(train)) for m in range(4)]
    _, records = base.f.dataset(base.ROOT)
    exo = np.stack([records[d]["exo"] for d in src])
    frac = np.stack([records[d]["frac"] for d in src])
    grid = base.f.GRID if levels == 4 else (.7, .8, .9, 1., 1.1, 1.2, 1.3)
    pairs = np.column_stack([grid, grid])
    env.reset(eps)
    trace, multipliers = [], []
    for step in range(95):
        if step % 12 == 0:
            scale = np.ones(len(eps))
            if step < 84:
                pred = base.f.forecasts(env.dyn, model, floor, env.state, env.prev_zone,
                                        exo, frac, step, pairs)
                scale = base.f.pick(pred, pairs)[:, 0]
            multipliers.append(scale)
        flow = base.f.command(model, env.state, env.x["exo"][:, step], scale, floor)
        _, _, _, _, info = env.step(base.f.park.air_to_action(flow))
        trace.append(np.c_[info["air"], env.state[:, 0], env.state[:, 2:].max(1)])
    np.savez_compressed(OUT / f"grid{levels}.npz", trace=np.stack(trace, axis=1),
                        scales=np.stack(multipliers, axis=1), source=src)


if __name__ == "__main__":
    plan(int(sys.argv[1]))
