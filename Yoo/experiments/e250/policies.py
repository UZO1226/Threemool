"""Daily rollouts of all deterministic three-condition policies, with train-only selection."""
from itertools import product
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e247"))
import planner as p

OUT = p.base.ROOT/"e250"
CODES = ["".join(map(str, a)) for a in product(range(4), repeat=3)]
DRAWS = p.timing.DRAWS
COLS = ["save_pct", "nh", "nh_min", "do_min"]


def rollout(world, split, draw, codes, smoke=False):
    train, dev, env, floor = p.base.world(world)
    days = train if split == "train" else dev
    if smoke:
        days = days[:2]
    members = 4 if split == "train" else 5
    eps = [(d, m) for d in days for m in range(members)]
    env.reset(eps*len(codes))
    n = len(eps)
    table = np.repeat([[int(v) for v in code] for code in codes], n, axis=0)
    rows = np.arange(len(table))
    noise = np.tile(p.timing.block_noise(draw, len(days)).repeat(members, axis=0), (len(codes), 1))
    model = joblib.load(p.base.ROOT/"e225/feedback.joblib")
    hist, picks = [], []
    for t in range(95):
        if t < 84 and t%12 == 0:
            group = np.where(env.state[:, 0] <= .3, 0, 1 if t == 0 else 2)
            action = table[rows, group]
            picks.append(action.copy())
        scale = p.LEVELS[action, int(t%12 >= 6)] + noise[:, t//12] if t < 84 else 1.
        _, step = p.advance(env, model, scale, floor)
        hist.append(step)
    metrics = p.base.metrics(np.stack(hist, 1)).reshape(len(codes), n, 4)
    assert np.isfinite(metrics).all()
    index = np.arange(len(days))[:, None]*5 + np.arange(members)
    for code, folder, filename, key in (
        ("111", p.timing.OUT, f"{world}_{split}_0_0.npz", "metrics"),
        ("012", p.base.ROOT/"yoo-fcsrl-review-loop/round-0082/verified-review-controls",
         f"{world}_{split}.npz", "skip0")
    ):
        if code in codes:
            with np.load(folder/filename) as saved:
                target = saved[key][DRAWS.index(draw), index.ravel()]
                np.testing.assert_allclose(metrics[codes.index(code)], target, atol=1e-7, rtol=0)
    return dict(day=np.repeat(days, members), member=env.member[:n], codes=codes, metrics=metrics,
                actions=np.stack(picks, 1).reshape(len(codes), n, 7).astype('uint8'))


def save(path, data):
    OUT.mkdir(exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    print(path.name, flush=True)


def relative(metrics, neutral):
    diff = metrics-neutral
    diff[..., 0] = 100*(1-metrics[..., 0]/neutral[..., 0])
    return diff


def physical(v):
    return (v[..., 0] >= 1)&(v[..., 1] <= .05)&(v[..., 2] <= 1860/432)&(v[..., 3] <= 720/432)


def select():
    all_metrics = []
    for g in range(16):
        with np.load(OUT/f"train_{g}.npz") as z:
            assert list(z["codes"]) == CODES[4*g:4*g+4]
            all_metrics.extend(z["metrics"])
    m = np.stack(all_metrics)
    assert m.shape == (64, 432, 4)
    neutral = m[CODES.index("111")]
    values = relative(m, neutral).mean(1)
    frame = pd.DataFrame(values, columns=COLS)
    frame["code"] = CODES
    frame["saved_m3"] = (neutral[:, 0]-m[..., 0]).mean(1)
    frame["cost_ok"] = frame.nh <= .05
    frame["physical_ok"] = physical(values)
    picked = {}
    for name, flag in [("objective","cost_ok"), ("operating","physical_ok")]:
        ordered = frame.loc[frame[flag]].sort_values(["saved_m3", "code"], ascending=[False, True])
        picked[name] = None if ordered.empty else str(ordered.iloc[0].code)
    frame.to_csv(HERE/"train.csv",index=False)
    (OUT/"selection.json").write_text(json.dumps(picked, indent=2)+"\n")
    print("Training-only choice", picked, flush=True)


def evaluate(world, draw):
    chosen = json.loads((OUT/"selection.json").read_text())
    codes = sorted(set(["111","012"]+[c for c in chosen.values() if c is not None]))
    save(OUT/f"{world}_dev_{draw}.npz", rollout(world, "dev", draw, codes))


def report():
    chosen = json.loads((OUT/"selection.json").read_text())
    rows = []
    for world in ("raw","refit"):
        relative_draws = []
        for draw in DRAWS:
            with np.load(OUT/f"{world}_dev_{draw}.npz") as z:
                codes = list(z["codes"])
                m = z["metrics"]
                relative_draws.append(relative(m,m[codes.index("111")]).reshape(len(codes),34,5,4))
        for label, v in [("clean",relative_draws[0]),("jitter",np.mean(relative_draws[1:],axis=0))]:
            daily = v.mean(2)
            ref = daily[codes.index("012")]
            blocks = (np.random.default_rng(250).integers(34,size=(5000,9,1))+np.arange(4))%34
            ids = blocks.reshape(5000,-1)[:,:34]
            for role,code in dict(neutral="111",reference="012",**chosen).items():
                if code is None:
                    continue
                policy = daily[codes.index(code)]
                a = policy.mean(0)
                lo,hi = np.quantile((policy-ref)[ids].mean(1),[.025,.975],axis=0)
                row = dict(world=world,mode=label,role=role,code=code,**dict(zip(COLS,a)),
                           ref90=.9*ref.mean(0)[0],ref_ok=physical(ref.mean(0)),physical=physical(a),
                           reaches=bool(physical(ref.mean(0)) and physical(a) and a[0]>=.9*ref.mean(0)[0]))
                for k, out in enumerate(COLS):
                    row[out+"_diff"] = (policy-ref).mean(0)[k]
                    row[out+"_lo"], row[out+"_hi"] = lo[k], hi[k]
                rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"evaluation.csv",index=False)
    print(df.query("mode=='jitter'").iloc[:,:12].to_string(index=False))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "smoke":
        for split, draw in [("train",-1),("dev",24401)]:
            rollout("raw",split,draw,["012","111"],True)
        print("Reference and neutral match archives")
    elif cmd == "train":
        g = int(args[0])
        save(OUT/f"train_{g}.npz", rollout("raw","train",-1,CODES[g*4:g*4+4]))
    elif cmd == "select":
        select()
    elif cmd == "evaluate":
        evaluate(args[0], int(args[1]))
    elif cmd == "report":
        report()
