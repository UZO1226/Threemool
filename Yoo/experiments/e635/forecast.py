"""Forecast downstream air at the last guarded decision from completed dates."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e623.verify import costs

KEY = ["seed", "stage", "world"]
ID = ["day", "member"]
ENDS = (95, 120)
FIELDS = ["air", "nh", "do", "mean_nh"]
FEATURES = ["nh_level", "do_level", "nh_change", "do_change", "last_volume", "extra", "remaining"]


def load(root):
    choices = pd.read_csv(HERE.parent/"e632/decisions.csv").query("mode=='both'").groupby(KEY)
    pairs = pd.read_csv(HERE.parent/"e634/pairs.csv").set_index(KEY + ID)
    records, cells = [], {}
    for key, group in choices:
        seed, stage, world = key
        file = Path(f"s{seed}") / f"{stage}_{world}.npz"
        with np.load(root/"e624_ranked_recovery_branches"/file) as f:
            tr, off, masks = f["original"], f["neutral"], f["masks"]
            index = pd.MultiIndex.from_arrays([f["day"], f["member"]], names=ID)
        with np.load(root/"e416_four_flow_choices"/file) as f:
            actions = f["actions"]
        group = group.set_index(ID).loc[index]
        lo = group["rank"].to_numpy().copy()
        hi = lo.copy()
        for pos, (day, member) in enumerate(index):
            ident = (*key, day, member)
            if ident not in pairs.index:
                continue
            pair = pairs.loc[ident]
            t = int(pair.step)
            lo[pos], hi[pos] = int(pair.low_rank), int(pair.high_rank)
            lower, higher = tr[lo[pos], pos], tr[hi[pos], pos]
            np.testing.assert_array_equal(lower[:t], higher[:t])
            available = actions[7 + masks[pos, lo[pos]] % 8, pos, :2]
            np.testing.assert_array_equal(available, [lower[t, 0], higher[t, 0]])
            extra = .25 * (available[1] - available[0])
            assert extra > 0 and 1 < t < max(ENDS)
            last = lower[t-1]
            change = last - lower[t-2]
            row = dict(zip(KEY + ID, ident)) | dict(pos=pos, prefix=int(pair.prefix),
                    cutoff=group.cutoff.iloc[pos], nh_level=last[1], do_level=last[2],
                    nh_change=change[1], do_change=change[2], last_volume=.25*last[0],
                    extra=extra, remaining=95-t, risk=bool(pair.high))
            for end in ENDS:
                future = .25 * (higher[t+1:end, 0] - lower[t+1:end, 0]).sum()
                total = .25 * (higher[:end, 0].sum() - lower[:end, 0].sum())
                np.testing.assert_allclose((extra if t < end else 0) + future, total, atol=1e-8, rtol=0)
                row[f"future{end}"], row[f"total{end}"] = future, total
            np.testing.assert_allclose(row["total120"], pair.morning_air, atol=1e-8, rtol=0)
            records.append(row)
        rr = np.arange(len(group))
        cells[key] = {end: (costs(off, end), costs(tr[lo, rr], end), costs(tr[hi, rr], end),
                            costs(tr[group["rank"].to_numpy(), rr], end)) for end in ENDS}
    assert len(records) == len(pairs) and pairs.index.is_unique
    return pd.DataFrame(records), cells


def forecast(frame):
    frame = frame.copy()
    dates = pd.to_datetime(frame.day)
    for cutoff, test in frame.groupby("cutoff").groups.items():
        train = frame[(frame.stage == "fit") & (dates + pd.Timedelta(days=1) < pd.Timestamp(cutoff))]
        ready = all(train.loc[train.world == w, "day"].nunique() >= 2 for w in ("raw", "refit"))
        current = frame.loc[test]
        direct = current.extra.to_numpy()[:, None]
        for world in ("raw", "refit"):
            src = train[train.world == world]
            frame.loc[test, f"dates_{world}"] = src.day.nunique()
            const = pred = np.broadcast_to(direct, (len(test), 2))
            if ready:
                w = 1 / src.groupby("day").day.transform("size").to_numpy()
                w /= w.sum()
                x = src[FEATURES].to_numpy()
                center = w @ x
                scale = np.sqrt(w @ ((x-center)**2))
                scale[scale < 1e-8] = 1
                y = src[["future95", "future120"]].to_numpy()
                model = Ridge(alpha=.1, solver="svd").fit((x-center)/scale, y, sample_weight=w)
                pred = direct + model.predict((current[FEATURES].to_numpy()-center)/scale)
                const = direct + w @ y
            for method, values in (("ridge", pred), ("mean", const)):
                for j, end in enumerate(ENDS):
                    frame.loc[test, f"{method}_{world}_{end}"] = np.where((end-95+current.remaining) > 0, values[:, j], 0.)
    for method, estimator, ends in (("joint", "ridge", ENDS), ("morning", "ridge", [120]),
                                    ("constant", "mean", ENDS)):
        cols = [f"{estimator}_{w}_{end}" for w in ("raw", "refit") for end in ends]
        assert np.isfinite(frame[cols]).all().all()
        frame[method] = (frame[cols] < 0).all(axis=1)
    frame["matched"] = frame.groupby(KEY + ["day", "prefix"]).joint.transform("mean")
    return frame


def evaluate(frame, cells, pilot):
    prev = pd.read_csv(HERE.parent/"e634/metrics.csv").set_index(KEY + ["method", "end"])
    rows = []
    for key, endpoints in cells.items():
        if pilot and key[0] != 11:
            continue
        g = frame[(frame.seed == key[0]) & (frame.stage == key[1]) & (frame.world == key[2])]
        for end, (base, low, high, original) in endpoints.items():
            for method in ("low", "high", "original", "risk", "constant", "morning", "joint", "matched"):
                outcome = {"low": low, "high": high, "original": original}.get(method)
                if outcome is None:
                    p = np.zeros(len(low))
                    p[g.pos] = g[method]
                    outcome = low + p[:, None] * (high-low)
                delta = (outcome-base).mean(axis=0)
                saving = -100 * delta[0] / base[:, 0].mean()
                passed = saving >= .5-1e-9 and (delta[1:] <= np.array([0, 0, .05])+1e-9).all()
                if method in ("low", "high", "original", "risk"):
                    old = prev.loc[(*key, method, end)]
                    np.testing.assert_allclose(np.r_[delta, saving], old[FIELDS+["saving"]].to_numpy(float),
                                               atol=1e-8, rtol=0)
                rows.append(dict(zip(KEY, key)) | dict(end=end, method=method, saving=saving, half=passed)
                            | dict(zip(FIELDS, delta)))
    return pd.DataFrame(rows)


def run(root, pilot):
    frame, cells = load(root)
    predictions = forecast(frame)
    metrics = evaluate(predictions, cells, pilot)
    print(metrics.groupby(["method", "stage", "end"]).half.sum().unstack(["stage", "end"]))
    if not pilot:
        predictions.to_csv(HERE/"predictions.csv", index=False)
        metrics.to_csv(HERE/"metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
