"""Compare schedule choices when interval volumes or terminal readout inputs are known."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_terminal import METHODS, PROJECT, WORLDS
from prescribe import by_date, objective
from profile_results import save_complete
from run_common import read_tables
from verify_common import choose

READOUTS = tuple(m for m in METHODS if m != "current_start")


def zero_first(values):
    values = np.asarray(values)
    assert values.shape == (21,) and np.isfinite(values).all()
    return np.r_[0., values]


def alternatives(pred_segment, actual_segment, pred_tail, actual_input_tail, actual_total):
    return {
        "morning": pred_segment + pred_tail,
        "known_interval": actual_segment + pred_tail,
        "known_end_states": pred_segment + actual_input_tail,
        "known_interval_and_states": actual_segment + actual_input_tail,
        "known_full_volume": actual_total,
    }


def compare(root, seed):
    folder = root / PROJECT / f"s{seed}"
    prev = pd.read_csv(folder / "schedule_loss_days_fit.csv").set_index(["day", "method"])
    data = by_date(read_tables(root, seed, "fit", False))
    dates, costs, volumes = (data[k] for k in ("day", "cost", "volume"))
    assert len(dates) == 12 and (volumes > 0).all() and prev.index.is_unique
    end_values = []
    for world in WORLDS:
        df = pd.read_csv(folder / f"observed_terminal_{world}.csv")
        assert (df.seed == seed).all() and (df.world == world).all()
        indexed = df.set_index(["day", "method", "code"]).sort_index()
        assert indexed.index.is_unique and len(indexed) == len(dates)*len(READOUTS)*21
        end_values.append(indexed)
    rows = []
    for i, day in enumerate(dates):
        actual = costs[:, i]
        true_volume = volumes[:, i]
        true_score = (100 * actual[..., 0] / true_volume[:, None]).min(axis=0)
        actual_segment, pred_segment, tail_at_end = [], [], []
        for w, world in enumerate(WORLDS):
            with np.load(folder / "history" / world / f"{day}.npz") as history:
                assert history["day"].item() == day
                np.testing.assert_array_equal(history["member"], np.arange(5))
                part, tail = [zero_first(history[k].mean(axis=0).ravel()) for k in ("during", "tail")]
                np.testing.assert_allclose(part + tail, actual[w, :, 0], atol=1e-9, rtol=0)
                actual_segment.append(part)
            with np.load(folder / "scenarios" / "fit" / world / f"{day}.npz") as simulated:
                assert simulated["day"].item() == day and simulated["during"].shape == (20,7,3)
                pred_segment.append(zero_first(simulated["during"].mean(axis=0).ravel()))
            values = {}
            for method in READOUTS:
                block = end_values[w].loc[(day, method)]
                np.testing.assert_array_equal(block.index, np.arange(1, 22))
                np.testing.assert_allclose(tail[1:], block.measured_m3, atol=1e-9, rtol=0)
                values[method] = zero_first(block.predicted_m3)
            tail_at_end.append(values)
        actual_segment, pred_segment = np.stack(actual_segment), np.stack(pred_segment)
        with np.load(folder / "plans" / "fit" / f"{day}.npz") as plan:
            assert plan["day"].item() == day and (plan["volume"] > 0).all()
            np.testing.assert_allclose(plan["during_only_cost"][..., 0], pred_segment, atol=1e-9, rtol=0)
            for method in READOUTS:
                pred_total = plan[method + "_cost"][..., 0]
                end_tail = np.stack([x[method] for x in tail_at_end])
                variants = alternatives(pred_segment, actual_segment, pred_total - pred_segment, end_tail, actual[..., 0])
                reference = prev.loc[(day, method)]
                for mode, air in variants.items():
                    full = actual[:, None].copy()
                    full[:, 0, :, 0] = air
                    den = plan["volume"][:, None]
                    code = choose(full, den, [0], False)
                    assert code == objective(full, den).item()
                    assert (actual[:, code, 1:] <= [0., 0., .05]).all()
                    if mode == "morning":
                        assert code == reference.known_water
                    if mode == "known_full_volume":
                        assert choose(full, true_volume[:, None], [0], False) == reference.best
                    best = true_score[int(reference.best)]
                    loss = best - true_score[code]
                    assert loss >= -1e-10
                    np.testing.assert_allclose(best, reference.best_pct, atol=1e-10, rtol=0)
                    rows.append(dict(seed=seed, day=day, method=method, mode=mode, code=code,
                                     best_code=int(reference.best), selected_pct=true_score[code], loss_pp=loss))
    result = pd.DataFrame(rows)
    assert len(result) == 12*len(READOUTS)*5
    zero_tail = result[result.method == "during_only"].pivot(index="day", columns="mode", values="code")
    np.testing.assert_array_equal(zero_tail.morning, zero_tail.known_end_states)
    np.testing.assert_array_equal(zero_tail.known_interval, zero_tail.known_interval_and_states)
    assert (result[result["mode"] == "known_full_volume"].groupby("day").code.nunique() == 1).all()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    combined = pd.concat([compare(args.root, s) for s in range(10, 15)], ignore_index=True)
    summary = (combined.groupby(["seed", "method", "mode"], as_index=False)
               .agg(days=("day", "nunique"), mean_selected_pct=("selected_pct", "mean"), mean_loss_pp=("loss_pp", "mean")))
    assert (summary.days == 12).all()
    save_complete(combined, args.root / PROJECT / "fit_segment_choices.csv")
    save_complete(summary, args.root / PROJECT / "fit_segment_loss.csv")
    print(summary[summary.method == "paired_fcsrl"].pivot(index="seed", columns="mode", values="mean_loss_pp"))
