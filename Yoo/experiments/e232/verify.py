"""Verify paired training and physical trajectories and calculate the frozen gates."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from signed import OUT, CONTROL, HERE, base, inputs, noise_for


def physical(trace):
    air, nh, do = trace.transpose(2, 0, 1)
    return np.column_stack((air.sum(1) * .25, nh.mean(1),
                            (nh > 4).sum(1) * 15, (do > 2).sum(1) * 15))


def verify():
    with np.load(OUT / "neutral.npz") as z:
        neutral = physical(z["trace"])
        pairs = list(zip(z["day"], z["member"]))
    source = base.ROOT / "e231/raw/train/feedback"
    with np.load(source / "0.001.npz") as z:
        bounds = np.ptp((z["metrics"] - neutral[:, None]).mean(0), axis=0)[2:]
    np.testing.assert_allclose(bounds, [4.30555556, 1.66666667], atol=1e-8)
    with np.load(source / "base.npz") as z:
        np.testing.assert_array_equal(neutral, physical(z["trace"]))
    train, _, native, floor = base.world("raw", exact=True)
    assert pairs == [(d, m) for d in train for m in range(4)]
    _, _, _, model = inputs()
    subset = np.array([0, 37, 178, 431])
    reference = json.loads((OUT / "preflight.json").read_text())
    rows, history = [], []
    native_schedules, native_traces = [], []
    for arm, root in (("binary", CONTROL / "narrow"), ("signed", OUT)):
        for seed in range(4):
            folder = root / f"ppo/seed{seed}"
            logs = pd.read_json(folder / "training.json", precise_float=True)
            assert logs["update"].tolist() == list(range(1, 121))
            samples = np.load(folder / "sampled.npy")
            np.testing.assert_array_equal(samples, np.load(CONTROL / f"narrow/ppo/seed{seed}/sampled.npy"))
            assert samples.shape == (120, 32)
            if arm == "signed":
                np.testing.assert_allclose(logs.cost.iloc[0], reference["initial"][seed], atol=5e-8)
            cfg = json.loads((folder / "last/config.json").read_text())
            assert cfg["cost_limit"] == (.05 if arm == "signed" else .1)
            history.append(logs.assign(arm=arm, seed=seed))
            cost = logs.cost.tail(20).mean()
            early = logs.lag.iloc[-20:-10].mean()
            drift = abs(logs.lag.tail(10).mean() - early) / max(early, 1e-12)
            converged = cost <= (.05 if arm == "signed" else .15) and drift <= .10
            for draw in range(-1, 8):
                with np.load(OUT / f"eval/{arm}{seed}_{draw}.npz") as z:
                    trace, actions = z["trace"], z["actions"]
                assert trace.shape == (432, 95, 3) and np.isfinite(trace).all()
                if draw in (-1, 7):
                    schedule = np.ones((len(subset), 1, 8))
                    mult = 1 + .3 * actions[subset]
                    noise = noise_for(draw, len(train))
                    if noise is not None:
                        mult = np.clip(mult + noise[subset], .7, 1.3)
                    schedule[:, 0, :7] = mult
                    native_schedules.append(schedule)
                    native_traces.append(trace[subset])
                values = physical(trace)
                gaps = values[:, 1:] - neutral[:, 1:]
                nh, nh_minutes, do_minutes = gaps.mean(0)
                air = 100 * (1 - values[:, 0] / neutral[:, 0]).mean()
                water = nh <= .05 and (gaps.mean(0)[1:] <= bounds + 1e-12).all()
                strict = nh <= .05 and nh_minutes <= 0 and do_minutes <= 0
                rows.append(dict(arm=arm, seed=seed, draw=draw, cost20=cost, drift=drift,
                                 converged=converged, nh=nh, nh_min=nh_minutes, do_min=do_minutes,
                                 air_saving=air, original_water=strict,
                                 original_daily_failure=(gaps > base.ALLOW).any(1).mean(),
                                 water=water, physical=bool(water and air >= 1),
                                 passed=bool(converged and water and air >= 1)))
    native.reset([pairs[i] for _ in native_schedules for i in subset])
    repeated = base.simulate(native, floor, model, np.concatenate(native_schedules))[0][:, 0]
    np.testing.assert_allclose(np.concatenate(native_traces), repeated, rtol=0, atol=1e-8)
    rows = pd.DataFrame(rows)
    days = rows[rows.draw == -1]
    draws = rows[rows.draw >= 0].groupby(["arm", "seed"])
    columns = ["nh", "nh_min", "do_min", "air_saving"]
    ranges = draws[columns].agg(["min", "max"])
    ranges.columns = ["_".join(t) for t in ranges.columns]
    ranges["physical_passes"] = draws.physical.sum()
    ranges["all_eight"] = ranges.physical_passes == 8
    days.to_csv(HERE / "stage1.csv", index=False)
    ranges.to_csv(HERE / "sensitivity.csv")
    rows.to_csv(OUT / "evaluations.csv", index=False)
    print(days.to_string(index=False), ranges.to_string(), sep="\n")
    print("Verified 72 full evaluations, 6080 independent native transitions and 4 paired sampling streams.")
    frame = pd.concat(history)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, (arm, label, threshold) in zip(axes, [("binary", "Binary", .15), ("signed", "Signed", .05)]):
        for seed, grp in frame[frame.arm == arm].groupby("seed"):
            ax[0].plot(grp["update"], grp.cost.rolling(10).mean(), label=str(seed))
            ax[1].plot(grp["update"], grp.lag)
        ax[0].axhline(threshold, color="grey", linestyle="--")
        ax[0].set_ylabel(label + (" failure fraction" if arm == "binary" else " NH4 gap (mg N/L)"))
        ax[1].set_ylabel("PID multiplier")
    axes[0, 0].legend(title="Seed", ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("PPO update")
    fig.tight_layout()
    fig.savefig(HERE / "learning.png", dpi=150)


if __name__ == "__main__":
    verify()
