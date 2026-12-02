"""Cross four schedules with five transition members at a common decision state."""
from collections import defaultdict
from copy import copy
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e248"))
import teacher

p = teacher.planner
OUT = p.base.ROOT / "e249"
DRAWS = p.timing.DRAWS


def short(obs, recent, stage):
    return np.column_stack((obs, obs[:, 0]-recent[-1], obs[:, 0]-recent[0],
                            np.full(len(obs), stage)))


def branches(env, model, floor, stage):
    n = len(env.member)
    fork = copy(env)
    idx = np.repeat(np.arange(n), 20)
    fork.x = {key: env.x[key][idx] for key in ("exo", "frac")}
    fork.state, fork.prev_zone, fork.prev_air = env.state[idx], env.prev_zone[idx], env.prev_air[idx]
    fork.member = np.tile(np.arange(5), n*4)
    acts = np.tile(np.repeat(np.arange(4), 5), n)
    hist = []
    for j in range(min(24, env.T-env.t)):
        scale = p.LEVELS[acts, int(j >= 6)] if j < 12 else 1.
        obs, trace = p.advance(fork, model, scale, floor)
        hist.append(trace)
        if j == 11:
            nxt = short(obs, [h[:, 1].astype('float32') for h in hist[-5:-1]], stage+1)
    h = np.stack(hist, 1)
    cost = (h[:, :, 1] > 4).astype(float) + (h[:, :, 2] > 2)
    safety = (cost * .9**np.arange(len(hist))).max(1)
    return (p.base.metrics(h).reshape(n, 4, 5, 4), nxt.reshape(n, 4, 5, -1),
            safety.reshape(n, 4, 5), h.reshape(n, 4, 5, len(hist), 3))


def generate(world, split, draw, smoke=False):
    train, dev, env, floor = p.base.world(world)
    days = train if split == "train" else dev
    if smoke:
        days = days[:2]
    n = len(days)
    draw_index = DRAWS.index(draw)
    member = (np.arange(n)+draw_index) % 5
    obs = env.reset(list(zip(days, member)))
    recent = [obs[:, 0].copy() for _ in range(4)]
    feedback = joblib.load(p.base.ROOT/"e225/feedback.joblib")
    noise = p.timing.block_noise(draw, n)
    rows = defaultdict(list)
    main = []
    for stage in range(7):
        ref = p.reference(env.state[:, 0], stage)
        metrics, nxt, safety, h = branches(env, feedback, floor, stage)
        values = dict(day=days, member=member, stage=np.full(n, stage), ref=ref,
                      x=short(obs, recent, stage), extra=np.c_[env.x["exo"][:, env.t, 5:],
                      env.x["frac"][:, env.t], env.prev_zone], outcome=metrics,
                      future=nxt.astype('float32'), safety=safety.astype('float32'))
        if split == "dev":
            values["direct"] = teacher.forecast(env, feedback, floor, stage)
        for key, value in values.items():
            rows[key].append(value)
        start = len(main)
        for t in range(stage*12, 95 if stage == 6 else (stage+1)*12):
            recent = [*recent[1:], obs[:, 0].copy()]
            scale = p.LEVELS[ref, int(t%12 >= 6)]+noise[:, stage] if t < 84 else 1.
            obs, trace = p.advance(env, feedback, scale, floor)
            main.append(trace)
            if draw == -1 and t == start+11:
                np.testing.assert_allclose(nxt[np.arange(n), ref, member], short(obs, recent, stage+1), atol=1e-6)
        if draw == -1:
            np.testing.assert_allclose(h[np.arange(n), ref, member, :12],
                                       np.stack(main[start:start+12], 1), atol=1e-8, rtol=0)
    metrics = p.base.metrics(np.stack(main, 1))
    controls = p.base.ROOT/"yoo-fcsrl-review-loop/round-0082/verified-review-controls"
    with np.load(controls/f"{world}_{split}.npz") as prior:
        np.testing.assert_allclose(metrics, prior["skip0"][draw_index, np.arange(n)*5+member], atol=1e-7, rtol=0)
    data = {k: np.concatenate(v) for k, v in rows.items()}
    assert all(np.isfinite(v).all() for k,v in data.items() if k != "day")
    if not smoke:
        dest = OUT/f"{world}_{split}_{draw}.npz"
        OUT.mkdir(exist_ok=True)
        tmp = dest.with_suffix(".part.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(dest)
    print(world, split, draw, n*7, "checked", flush=True)


def load(world, split):
    parts = defaultdict(list)
    for draw in DRAWS:
        with np.load(OUT/f"{world}_{split}_{draw}.npz") as z:
            for k in z.files:
                parts[k].append(z[k])
            parts["draw"].append(np.full(len(z["day"]), draw))
    return {k: np.concatenate(v) for k, v in parts.items()}


if __name__ == "__main__":
    generate(sys.argv[1], sys.argv[2], int(sys.argv[3]), "smoke" in sys.argv[4:])
