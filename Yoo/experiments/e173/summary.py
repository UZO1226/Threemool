"""Apply the fixed paired-date gate to the eight feasibility probe seeds."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("/home/jio/fcsrl_src/results/e173/main")
ARMS = ["single", "mixed", "vrex", "frozen", "history"]


def main():
    days = pd.concat([pd.read_csv(OUT / f"{arm}_{seed}/daily.csv").assign(arm=arm, seed=seed)
                      for arm in ARMS for seed in range(8)])
    assert len(days) == 40 * 40
    labels = days.groupby("date")[["safe", "positive"]]
    assert (labels.nunique() == 1).all().all()
    eligible = days.groupby("date").ap.count()
    assert ((eligible == 40) | (eligible == 0)).all()
    means = days.groupby(["arm", "seed"])[["ap", "mae"]].mean()
    means.to_csv(OUT / "seed_metrics.csv")
    tail = []
    for arm in ARMS:
        for seed in range(8):
            log = pd.read_csv(OUT / f"{arm}_{seed}/loss.csv")
            assert len(log) == 512 and np.isfinite(log[["loss", "variance"]]).all().all()
            tail.append(dict(arm=arm, seed=seed, last64_variance=log.variance.iloc[-64:].mean()))
    variance = pd.DataFrame(tail).groupby("arm").last64_variance.mean()
    summary = means.groupby("arm").mean().join(variance)
    summary.to_csv(OUT / "summary.csv")
    wide = means.ap.unstack("arm")
    pairs = wide[["vrex"]].copy()
    closes = []
    rng = np.random.default_rng(0)
    blocks = ((rng.integers(40, size=(2000, 8, 1)) + np.arange(5)) % 40).reshape(2000, 40)
    day_ap = days.groupby(["date", "arm"]).ap.mean().unstack()
    for base in ("mixed", "history"):
        pairs[base] = wide.vrex-wide[base]
        delta = (day_ap.vrex-day_ap[base]).to_numpy()
        draws = np.nanmean(delta[blocks], axis=1)
        assert np.isfinite(draws).all()
        low, high = np.quantile(draws, [.025, .975])
        closes.append(dict(comparison="vrex-"+base, difference=float(np.nanmean(delta)),
                           lower=float(low), upper=float(high), seeds_gain01=int((pairs[base] >= .01).sum())))
    joint = int((pairs[["mixed", "history"]] >= .01).all(axis=1).sum())
    known = days[(days.arm=="mixed") & (days.seed==0)]
    answer = dict(eligible_days=int((eligible == 40).sum()), safe_windows=int(known.safe.sum()),
                  event_windows=int(known.positive.sum()), joint_seeds=joint, comparisons=closes)
    answer["passed"] = answer["eligible_days"] >= 20 and joint >= 6 and all(c["lower"] > 0 for c in closes)
    pairs.to_csv(OUT / "paired.csv")
    (OUT / "decision.json").write_text(json.dumps(answer, indent=2))
    print(summary.to_string(), json.dumps(answer, indent=2), sep="\n")


if __name__ == "__main__":
    main()
