"""Evaluate fixed phase choices using five dynamics from each identical snapshot."""
from copy import copy
from pathlib import Path
import sys
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e241'))
from branches import advance, base

OUT = base.ROOT / "e245"


def branch(parent, model, floor, phase):
    fork = copy(parent)
    # BatchEnv.step rebinds state, prev_air and prev_zone. Exogenous arrays are read-only.
    fork.member = np.tile(np.arange(5), len(parent.member)//5)
    h = []
    for i in range(24):
        sign = (i < 6) - int(6 <= i < 12)
        h.append(advance(fork, model, 1 + phase*sign/10, floor)[1])
    return np.stack(h, axis=1)


def run(world, split, smoke):
    train, dev, env, floor = base.world(world)
    days = np.asarray(train if split == "train" else dev)
    if smoke:
        days = days[:3]
    visitor = np.arange(len(days)) % 5
    eps = [(d, m) for d, m in zip(days, visitor) for _ in range(5)]
    obs = env.reset(eps)
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    past = [obs[:, 0].copy() for _ in range(4)]
    samples = {k: [] for k in ("day", "visitor", "stage", "obs", "metrics")}
    main = []
    for t in range(95):
        if t % 12 == 0 and t < 84:
            low = env.state[:, 0] <= .3
            if t <= 60:
                selection = ~low[::5]
                x = np.c_[obs, obs[:, 0]-past[-1], obs[:, 0]-past[0]]
                np.testing.assert_array_equal(x, np.repeat(x[::5], 5, axis=0))
                before = env.state.copy()
                trials = []
                for phase in (0, 1, -1):
                    h = branch(env, model, floor, phase)
                    measures = np.stack([base.metrics(h[:, :12]), base.metrics(h)], axis=-2)
                    trials.append(measures.reshape(len(days), 5, 2, 4))
                    if phase == 0:
                        neutral_first = h.reshape(len(days), 5, 24, 3)[np.arange(len(days)), visitor, 0].copy()
                np.testing.assert_array_equal(before, env.state)
                assert env.t == t
                for k, val in dict(day=days, visitor=visitor, stage=np.full(len(days), t//12),
                                   obs=x[::5], metrics=np.stack(trials, axis=1)).items():
                    samples[k].append(val[selection])
        past = [*past[1:], obs[:, 0].copy()]
        obs, trace = advance(env, model, np.where(low, .9, 1.) if t < 84 else 1., floor)
        main.append(trace[::5])
        if t % 12 == 0 and t <= 60:
            np.testing.assert_array_equal(trace[::5][selection], neutral_first[selection])
    with np.load(base.ROOT / f"e244/{world}_{split}_1_0.npz") as old:
        idx = 5*np.arange(len(days)) + visitor
        np.testing.assert_array_equal(old["day"][idx], days)
        np.testing.assert_array_equal(old["trace"][idx], np.stack(main, 1))
    if not smoke:
        OUT.mkdir(exist_ok=True)
        tmp = OUT / f"{world}_{split}.part.npz"
        np.savez_compressed(tmp, **{k: np.concatenate(v) for k,v in samples.items()})
        tmp.replace(OUT / f"{world}_{split}.npz")
    print(world, split, len(days), sum(map(len, samples["obs"])), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], "smoke" in sys.argv[3:])
