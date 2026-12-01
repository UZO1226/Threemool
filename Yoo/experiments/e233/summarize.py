"""Verify training pairings, reconstruct PID values and evaluate all policies in physical units."""
import json
import numpy as np
import pandas as pd

from scale import HERE, OUT, base, inputs, noise_for
from residual import metrics as physical

LIMIT = np.array([.05, 1860 / 432, 720 / 432])


def stats(trace, neutral):
    values = physical(trace)
    assert np.isfinite(values).all() and values.shape == neutral.shape
    delta = values[:, 1:] - neutral[:, 1:]
    nh, nh_min, do_min = delta.mean(0)
    saving = 100 * np.mean(1 - values[:, 0] / neutral[:, 0])
    water = (delta.mean(0) <= LIMIT + 1e-12).all()
    return dict(nh=nh, nh_min=nh_min, do_min=do_min, save=saving,
                slope=nh / saving if saving >= .05 else np.nan,
                strict_water=nh <= .05 and nh_min <= 0 and do_min <= 0,
                daily_failure=(delta > base.ALLOW).any(1).mean(), physical=water and saving >= 1)


def learning(folder, scale, seed, length):
    path = folder / f"ppo/seed{seed}"
    rows = json.loads((path / "training.json").read_text())
    assert [r["update"] for r in rows] == list(range(1, length + 1))
    cfg = json.loads((path / "last/config.json").read_text())
    assert cfg["cost_limit"] == .05 * scale
    expected = np.random.default_rng(seed).integers(432, size=(length, 32))
    np.testing.assert_array_equal(np.load(path / "sampled.npy"), expected)
    previous = accumulator = 0.
    for r in rows:
        error = r["cost"] - .05 * scale
        accumulator = max(-1.5, accumulator + error)
        pid = np.clip(2 * error + .2 * accumulator + .1 * max(0, error - previous), 0, 20)
        np.testing.assert_allclose(pid, r["lag"], atol=1e-10, rtol=0)
        previous = error
    early, late = np.array([r["lag"] for r in rows[-20:]]).reshape(2, 10).mean(1)
    drift = abs(late - early) / max(early, 1e-12)
    cost = np.mean([r["cost"] for r in rows[-20:]]) / scale
    close = max(early, late) < .1
    return dict(cost20=cost, first=rows[0]["cost"] / scale, lag_early=early, lag_late=late,
                drift=drift, old_converged=cost <= .05 and drift <= .1,
                converged=cost <= .05 and (drift <= .1 or close))


def main():
    with np.load(base.ROOT / "e229/neutral.npz") as z:
        neutral = physical(z["trace"])
        pairs = list(zip(z["day"], z["member"]))
    with np.load(base.ROOT / "e231/raw/train/feedback/0.001.npz") as z:
        measured = np.ptp((z["metrics"] - neutral[:, None]).mean(0), axis=0)[2:]
        np.testing.assert_allclose(measured, LIMIT[1:], atol=1e-12)
    rows, audits, references = [], [], []
    native_scales, expected_traces, ids = [], [], []
    for scale in (1, 5):
        folder = OUT / f"x{scale}"
        for seed in range(4, 8):
            fit = learning(folder, scale, seed, 240)
            for draw in range(-1, 8):
                with np.load(folder / f"eval/seed{seed}_{draw}.npz") as z:
                    h, actions = z["trace"], z["actions"]
                assert h.shape == (432, 95, 3)
                result = stats(h, neutral)
                rows.append(dict(scale=scale, seed=seed, draw=draw, **fit, **result,
                                 passed=fit["converged"] and result["physical"]))
                if draw in (-1, 7):
                    subset = [0, 49, 138, 431]
                    executed = 1 + .3 * actions[subset]
                    if draw >= 0:
                        executed = np.clip(executed + noise_for(draw, 108)[subset], .7, 1.3)
                    native_scales.extend(np.column_stack([executed, np.ones(len(subset))]))
                    expected_traces.extend(h[subset])
                    ids.extend(subset)
        archived = OUT / "review" / ("long" if scale == 1 else "scaled")
        for seed in range(4):
            fit = learning(archived, scale, seed, 360 if scale == 1 else 240)
            with np.load(archived / f"eval/seed{seed}_-1.npz") as z:
                result = stats(z["trace"], neutral)
            audits.append(dict(scale=scale, seed=seed, **fit, **result,
                               passed=fit["converged"] and result["physical"]))
    frame = pd.DataFrame(rows)
    initial = frame.query("draw == -1").pivot(index="seed", columns="scale", values="first")
    np.testing.assert_allclose(initial[1], initial[5], atol=5e-8, rtol=1e-7)
    _, _, env, floor = base.world("raw", exact=True)
    _, _, _, model = inputs()
    env.reset([pairs[i] for i in ids])
    native = base.simulate(env, floor, model, np.array(native_scales)[:, None, :])[0][:, 0]
    np.testing.assert_allclose(native, expected_traces, rtol=0, atol=1e-8)
    for path in sorted((OUT / "references").glob("*.npz")):
        with np.load(path) as z:
            h = z["trace"]
            if path.stem == "pair":
                assert np.all(z["source"][4:] < z["day"][4:])
        for start in (0, 4):
            references.append(dict(policy=path.stem, days=108-start//4, **stats(h[start:], neutral[start:])))
    assert len(references) == 14
    frame.to_csv(OUT / "all.csv", index=False)
    primary = frame[frame.draw == -1]
    primary.to_csv(HERE / "stage1.csv", index=False)
    sensitivity = frame[frame.draw >= 0].groupby(["scale", "seed"])
    extent = sensitivity[["save", "nh", "nh_min", "do_min"]].agg(["min", "max"])
    extent.columns = ["_".join(col) for col in extent.columns]
    extent["passes"] = sensitivity.physical.sum()
    extent.to_csv(HERE / "sensitivity.csv")
    pd.DataFrame(audits).to_csv(HERE / "review_controls.csv", index=False)
    pd.DataFrame(references).to_csv(HERE / "references.csv", index=False)
    print(primary.to_string(index=False))
    print("PID and 6080 native transitions verified. Stage 1:", primary.groupby("scale").passed.sum().to_dict())


if __name__ == "__main__":
    main()
