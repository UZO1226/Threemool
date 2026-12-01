"""Replay train-date planning and fixed multipliers against the same neutral controller."""
from scale import OUT, inputs, base
import numpy as np


def run():
    eps, env, floor, model = inputs()
    folder = OUT / "references"
    folder.mkdir(exist_ok=True)
    days = [d for d, _ in eps[::4]]
    assert days == sorted(days)
    source = [days[max(0, index - 1)] for index in range(len(days)) for _ in range(4)]
    _, records = base.f.dataset(base.ROOT)
    exo = np.stack([records[d]["exo"] for d in source])
    fractions = np.stack([records[d]["frac"] for d in source])
    candidates = base.f.candidates("pair")
    env.reset(eps)
    trace, schedule = [], []
    for step in range(95):
        if step % 12 == 0:
            if step < 84:
                scores = base.f.forecasts(env.dyn, model, floor, env.state, env.prev_zone,
                                          exo, fractions, step, candidates)
                selected = base.f.pick(scores, candidates)
            else:
                selected = np.ones((len(eps), 2))
            schedule.append(selected)
            print("planner block", step // 12, flush=True)
        scale = selected[:, int(step % 12 >= 6)]
        flow = base.f.command(model, env.state, env.x["exo"][:, step], scale, floor)
        _, _, _, _, info = env.step(base.f.park.air_to_action(flow))
        trace.append(np.c_[info["air"], env.state[:, 0], env.state[:, 2:].max(1)])
    np.savez_compressed(folder / "pair.npz", trace=np.stack(trace, axis=1),
                        scales=np.stack(schedule, axis=1), source=source, day=[d for d, m in eps])
    for factor in (.995, .99, .985, .98, .97, .95):
        env.reset(eps)
        scales = np.full((len(eps), 1, 8), factor)
        scales[:, :, -1] = 1.
        h = base.simulate(env, floor, model, scales)[0][:, 0]
        np.savez_compressed(folder / f"fixed{factor}.npz", trace=h)


if __name__ == "__main__":
    run()
