"""Score predictions and actions from the held transition member by seed and day."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from data import HERE, OUT, load, p
from probe import ARMS, relative

WORLDS = ("raw", "refit")


def assess(truth, pred, ref):
    n = len(ref)
    alt = np.arange(4) != ref[:, None]
    row = {}
    for k, label in enumerate(("air", "nh")):
        y = truth[:, :, k][alt].reshape(n, 3)
        hat = pred[:, :, k][alt].reshape(n, 3)
        row[f"rho_{label}"] = spearmanr(y.ravel(), hat.ravel()).statistic
        a, b = rankdata(y, axis=1)-2, rankdata(hat, axis=1)-2
        den = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
        ok = den > 0
        row[f"within_{label}"] = ((a[ok]*b[ok]).sum(1)/den[ok]).mean()
        row[f"n_within_{label}"] = int(ok.sum())
    pick = p.choose(pred[:, :, [0, 1, 1, 2]], ref)
    air, nh, do = truth[np.arange(n), pick].mean(0)
    row.update(saved_m3=-air, delta_nh=nh, delta_do_min=do, changed=np.mean(pick != ref))
    return row


def day_interval(dev, truth, models):
    # Resample complete ordered dates and re-rank observations in each replicate.
    ref = dev["ref"]
    alt = np.arange(4) != ref[:, None]
    labels = truth[:, :, 1][alt]
    days = np.repeat(dev["day"], 3)
    dates = np.unique(days)
    ids = np.stack([np.flatnonzero(days == d) for d in dates])
    hats = np.stack([np.stack([pair[a][:, :, 1][alt] for a in ("repr", "short")]) for pair in models])
    rng = np.random.default_rng(249)
    contrasts = []
    for _ in range(500):
        blocks = (rng.integers(len(dates), size=(9, 1)) + np.arange(4)) % len(dates)
        obs = ids[blocks.ravel()[:len(dates)]].ravel()
        a = rankdata(labels[obs])
        b = rankdata(hats[:, :, obs], axis=-1)
        a -= a.mean()
        b -= b.mean(-1, keepdims=True)
        corr = np.sum(a*b, axis=-1)/(np.linalg.norm(a)*np.linalg.norm(b, axis=-1))
        contrasts.append(np.mean(corr[:, 0]-corr[:, 1]))
    return np.quantile(contrasts, [.025, .975])


def report():
    rows, checks = [], []
    for world in WORLDS:
        dev = load(world, "dev")
        n = len(dev["day"])
        truth = relative(dev["outcome"][np.arange(n), :, dev["member"]][:, :, [0, 1, 3]], dev["ref"])
        direct = relative(dev["direct"][..., [0, 1, 3]], dev["ref"])
        for name, pred in (("direct", direct), ("oracle", truth)):
            rows.append(dict(world=world, arm=name, seed=-1, **assess(truth, pred, dev["ref"])))
        models = []
        for seed in range(8):
            with np.load(OUT/f"probe_{world}_{seed}.npz") as z:
                for key in ("member", "day", "stage", "draw"):
                    np.testing.assert_array_equal(z[key], dev[key])
                models.append({arm: z[arm] for arm in ("repr", "short")})
                for arm in ARMS:
                    rows.append(dict(world=world, arm=arm, seed=seed, **assess(truth, z[arm], dev["ref"])))
        frame = pd.DataFrame([r for r in rows if r["world"] == world])
        avg = frame.groupby("arm").mean(numeric_only=True)
        delta = frame.pivot(index="seed", columns="arm", values="rho_nh").drop(index=-1)
        paired = (delta["repr"]-delta["short"]).to_numpy()
        boot = np.random.default_rng(249).choice(paired, (5000, 8)).mean(1)
        low, high = np.quantile(boot, [.025, .975])
        day_low, day_high = day_interval(dev, truth, models)
        versus_shuffle = avg.loc["repr","rho_nh"]-avg.loc["shuffle","rho_nh"]
        for arm in ARMS:
            gaps = avg.loc[arm, ["rho_air", "rho_nh", "saved_m3"]] - avg.loc["direct", ["rho_air", "rho_nh", "saved_m3"]]
            checks.append(dict(world=world, arm=arm, **{f"vs_direct_{k}":v for k,v in gaps.items()},
                               beats_direct=(gaps>0).all(), repr_vs_short=paired.mean(), seed_low=low,
                               seed_high=high, day_low=day_low, day_high=day_high, repr_vs_shuffle=versus_shuffle,
                               repr_pass=paired.mean()>=.03 and low>0 and versus_shuffle>0))
    frame, criteria = pd.DataFrame(rows), pd.DataFrame(checks)
    assert len(frame) == 68 and frame.notna().all().all() and len(criteria) == 8
    frame.to_csv(HERE/"scores.csv", index=False)
    criteria.to_csv(HERE/"criteria.csv", index=False)
    print(frame.groupby(["world", "arm"])[["rho_air", "rho_nh", "saved_m3", "delta_nh", "delta_do_min"]].mean().round(5))
    print(criteria.to_string(index=False))


if __name__ == "__main__":
    report()
