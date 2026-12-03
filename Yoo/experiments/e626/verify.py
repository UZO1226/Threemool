"""Replay each recorded decision from scalar plant routes and audit its sensor support."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e616 import verify as prior
from e623.verify import costs


def audit(root):
    keys = ["seed", "stage", "world"]
    ids = ["day", "member"]
    decisions = pd.read_csv(HERE / "decisions.csv").fillna({"training_days": ""})
    metrics = pd.read_csv(HERE / "metrics.csv").set_index(keys + ["method", "end"])
    readings = pd.read_csv(prior.part.late.HERE / "decisions.csv").query("method=='after'").groupby(keys)
    anchors = pd.read_csv(HERE.parent / "e616/decisions.csv").query("method=='table'").groupby(keys)
    inputs = []
    checked = 0
    assert not decisions.duplicated(keys + ids).any()
    for key, group in decisions.groupby(keys):
        (day, member, routes, paths, off), code, _ = prior.scalar_case(root, *key)
        rr = np.arange(len(day))
        index = pd.MultiIndex.from_arrays([day, member], names=ids)
        saved = group.set_index(ids).loc[index].reset_index()
        observed = readings.get_group(key).set_index(ids).reindex(index).reset_index()
        program = observed.program.fillna(0).to_numpy(int)
        masks = routes[27 + prior.part.late.options(program), rr[:, None]]
        anchor = anchors.get_group(key).set_index(ids).reindex(index).a0.fillna(0).to_numpy(int)
        low = paths[masks[rr, saved.low_id], rr]
        high = paths[masks[rr, saved.high_id], rr]
        cut = np.where(code, 15 + 6*((code-1)//3), 0)
        active = code > 0
        for traces, recorded in ((low, saved.lower), (high, saved.upper)):
            np.testing.assert_allclose(traces[rr[active], cut[active], 0], recorded[active], atol=1e-9, rtol=0)
        prefix = np.arange(low.shape[1])[None, :] < cut[:, None]
        np.testing.assert_array_equal((low-high)*prefix[:, :, None], 0)
        observed["average_flow"] = (low[..., 0]*prefix).sum(axis=1)/np.maximum(cut, 1)
        observed["average_nh"] = (low[..., 1]*prefix).sum(axis=1)/np.maximum(cut, 1)
        observed["gap"] = np.where(active, high[rr, cut, 0] - low[rr, cut, 0], 0)
        inputs.append(observed.assign(stage=key[1], world=key[2]))
        usable = observed.gap > 0
        for field, rows in saved.groupby("field").groups.items():
            if field in ("low", "high"):
                demand = field == "high"
            else:
                values = observed.loc[rows, field]
                np.testing.assert_allclose(values, saved.loc[rows, "sensor_value"], equal_nan=True, atol=1e-9, rtol=0)
                demand = (values > saved.loc[rows, "threshold"]) == saved.loc[rows, "above"]
            np.testing.assert_array_equal(usable[rows] & demand, saved.loc[rows, "sensor_high"])
        # Conditional expectation of choosing exactly the observed number in each day.
        selected = saved.sensor_high.astype(float)
        rate = selected[usable].groupby(saved.day[usable]).mean()
        prob = saved.day.map(rate).fillna(0).where(usable, 0).to_numpy()
        policies = dict(table=paths[masks[rr, anchor], rr], e621=paths[masks[rr, saved.original], rr],
                        high=high, low=low, sensor=np.where(selected.to_numpy(bool)[:, None, None], high, low),
                        constant=np.where((saved.constant=="high").to_numpy()[:, None, None], high, low))
        for end in (95, 120, 191):
            reference = costs(off, end).mean(axis=0)
            aggregates = {name: costs(trace, end).mean(axis=0) for name, trace in policies.items()}
            aggregates["matched"] = (prob[:, None]*costs(high, end) + (1-prob[:, None])*costs(low, end)).mean(axis=0)
            for name, total in aggregates.items():
                record = metrics.loc[(*key, name, end)]
                delta = total-reference
                saving = -100*delta[0]/reference[0]
                np.testing.assert_allclose([*delta, saving], record[["air","nh","do","mean_nh","saving"]].to_numpy(float),
                                           atol=1e-8, rtol=0)
                water = (delta[1:] <= np.array([0, 0, .05])+1e-9).all()
                assert record.water == water and record.half == (water and saving >= .5-1e-9)
                checked += 1
    donors = pd.concat(inputs).query("stage=='fit'")
    first_check = decisions.query("stage=='check'").day.min()
    for item in decisions[["stage","day","cutoff","training_days","field","threshold","above"]].drop_duplicates().itertuples():
        date = pd.Timestamp(item.day if item.stage=="fit" else first_check)
        monday = date - pd.Timedelta(days=date.weekday())
        assert item.cutoff == str(monday.date())
        eligible = donors[pd.to_datetime(donors.day) + pd.Timedelta(days=1) < monday]
        days = sorted(set(eligible.day))
        assert item.training_days == ("|".join(days) if len(days)>=2 else "")
        if item.field not in ("low", "high"):
            eligible = eligible.query("gap>0")
            candidates = eligible[item.field].quantile([.25,.5,.75])
            assert np.min(np.abs(candidates-item.threshold)) < 1e-8
            chosen = (eligible[item.field] > item.threshold) == item.above
            assert eligible[chosen].groupby("world").day.nunique().reindex(["raw","refit"],fill_value=0).min() >= 2
    assert checked == len(metrics) == 420 and len(decisions) == 1200
    print(f"Verified {len(decisions)} decisions and {checked} endpoint records")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
