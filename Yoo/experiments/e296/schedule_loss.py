"""Score the original air estimates over the same actually water-feasible daily schedules."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_terminal import METHODS, PROJECT, WORLDS
from prescribe import LIMIT, by_date, objective
from profile_results import save_complete
from run_common import read_tables
from run_stopping import baseline, check_path, options
from verify_common import choose


def score(root, seed, stage):
    folder = root / PROJECT / f"s{seed}"
    operated = pd.read_csv(folder / f"operated_{stage}.csv")
    tables = read_tables(root, seed, stage, False)
    data = by_date(tables)
    days, cost, volume = (data[key] for key in ("day", "cost", "volume"))
    assert cost.shape == (2, 12, 22, 4) and (volume > 0).all()
    oracle = objective(cost, volume)
    scores = (100 * cost[..., 0] / volume[:, :, None]).min(axis=0)
    safe = (cost[..., 1:] <= LIMIT).all(axis=(0, 3))
    np.testing.assert_array_equal(oracle, np.where(safe, scores, -np.inf).argmax(axis=1))
    for world, table in zip(WORLDS, tables):
        path = root / "e291_common_schedule" / f"s{seed}" / stage / world / "common_oracle.npz"
        with np.load(path) as trace:
            ids = check_path(trace, table, baseline(root, seed, stage, world), options(table["delta"]))
            np.testing.assert_array_equal(ids, np.repeat(oracle, 5))

    rows = []
    for i, day in enumerate(days):
        observed = operated[operated.day == day].set_index(["method", "world"])
        assert len(observed) == len(METHODS) * len(WORLDS) and observed.index.is_unique
        with np.load(folder / "plans" / stage / f"{day}.npz") as plan:
            assert plan["day"].item() == day
            den = plan["volume"][:, None]
            assert (den > 0).all()
            for method in METHODS:
                prediction = plan[method + "_cost"][:, None]
                original = choose(prediction, den, [0], False)
                assert original == int(plan[method])
                for w, world in enumerate(WORLDS):
                    row = observed.loc[(method, world)]
                    assert row.code == original
                    np.testing.assert_allclose(
                        row[["measured_saved_m3", "nh", "do", "mean_nh4"]].to_numpy(float),
                        cost[w, i, original], atol=1e-9, rtol=0)
                tested = prediction.copy()
                tested[..., 1:] = cost[:, i:i+1, :, 1:]
                code = int(objective(tested, den).item())
                assert code == choose(tested, den, [0], False) and safe[i, code]
                loss = scores[i, oracle[i]] - scores[i, code]
                assert loss >= -1e-10
                rows.append(dict(seed=seed, stage=stage, method=method, day=day,
                                 operated=original, known_water=code, best=int(oracle[i]),
                                 selected_pct=scores[i, code], best_pct=scores[i, oracle[i]], loss_pp=loss))
    detail = pd.DataFrame(rows)
    summary = (detail.assign(neutral=detail.known_water == 0, reversal=detail.selected_pct < 0,
                             same_best=detail.loss_pp.abs() <= 1e-10)
               .groupby(["seed", "stage", "method"], as_index=False)
               .agg(days=("day", "nunique"), mean_selected_pct=("selected_pct", "mean"),
                    mean_best_pct=("best_pct", "mean"), mean_loss_pp=("loss_pp", "mean"),
                    neutral_days=("neutral", "sum"), sign_reversal_days=("reversal", "sum"),
                    best_score_days=("same_best", "sum")))
    assert (summary.days == 12).all()
    return summary, detail


def publish_loss(root, seed, stage):
    folder = root / PROJECT / f"s{seed}"
    summary, detail = score(root, seed, stage)
    save_complete(detail, folder / f"schedule_loss_days_{stage}.csv")
    save_complete(summary, folder / f"schedule_loss_{stage}.csv")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("stage", choices=("fit", "check"))
    args = p.parse_args()
    publish_loss(args.root, args.seed, args.stage)
