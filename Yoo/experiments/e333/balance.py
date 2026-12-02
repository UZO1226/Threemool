"""Integrate logged airflow at policy, amendment and shield for each paired day."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TERMS = ["actor", "amendment", "shield", "delivered"]
PHASES = ["before", "first", "second", "after", "overnight"]


def decompose(source, neutral, codes):
    assert source.shape == neutral.shape and source.shape[1:] == (120, 3)
    np.testing.assert_array_equal(neutral[:, :, 0], neutral[:, :, 1])
    delta = source-neutral
    actor, requested, delivered = delta.transpose(2, 0, 1)
    correction = (source[:, :, 2]-source[:, :, 1]) - (neutral[:, :, 2]-neutral[:, :, 1])
    terms = np.stack((actor, requested-actor, correction, delivered), axis=-1)
    np.testing.assert_allclose(terms[:, :, :3].sum(axis=2), delivered, atol=1e-10, rtol=0)
    start = np.where(codes > 0, 6*((codes-1)//3), 120)[:, None]
    t = np.arange(120)[None, :]
    masks = (t<start, (t>=start)&(t<start+6), (t>=start+6)&(t<start+12), t>=start+12)
    masks = [m & (t<95) for m in masks] + [np.broadcast_to(t>=95, actor.shape)]
    np.testing.assert_array_equal(np.stack(masks).sum(axis=0), np.ones_like(actor))
    np.testing.assert_array_equal(terms[masks[0]], 0.)
    np.testing.assert_array_equal(terms[codes==0], 0.)
    np.testing.assert_array_equal(terms[:, 95:, 1], 0.)
    volumes = np.stack([(terms*mask[:, :, None]).sum(axis=1)*.25 for mask in masks], axis=1)
    np.testing.assert_allclose(volumes.sum(axis=1), terms.sum(axis=1)*.25, atol=1e-8, rtol=0)
    return volumes


def summarize(root):
    src = root / "e333_command_balance"
    dates, rows = [], []
    expected = pd.read_csv(HERE.parent / "e332/metrics.csv").set_index(["seed", "stage", "world", "arm", "horizon"])
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            for world in ("raw", "refit"):
                cell = src / f"s{seed}" / stage / world
                with np.load(cell / "neutral.npz") as f:
                    neutral, days, members = f["commands"], f["day"], f["member"]
                for arm in ("original", "conditional"):
                    with np.load(cell / (arm + ".npz")) as f:
                        np.testing.assert_array_equal(f["day"], days)
                        np.testing.assert_array_equal(f["member"], members)
                        volumes = decompose(f["commands"], neutral, f["code"])
                    np.testing.assert_array_equal(days, np.repeat(days[::5], 5))
                    np.testing.assert_array_equal(members, np.tile(np.arange(5), len(days)//5))
                    key = dict(seed=seed, stage=stage, world=world, arm=arm)
                    by_date = volumes.reshape(-1, 5, len(PHASES), len(TERMS)).mean(axis=1)
                    for d, values in zip(days[::5], by_date, strict=True):
                        for phase, v in zip(PHASES, values, strict=True):
                            dates.append(dict(**key, day=d, phase=phase, **dict(zip(TERMS, v))))
                    means = by_date.mean(axis=0)
                    day, tail = means[:4].sum(axis=0), means[4]
                    for h, value in (("day", day), ("total", day+tail)):
                        old = expected.loc[(seed, stage, world, arm, h)]
                        np.testing.assert_allclose(value[-1], old.air, atol=1e-8, rtol=0)
                    row = dict(**key, day=day[-1], total=day[-1]+tail[-1],
                               lost_saving=day[-1]<0 and day[-1]+tail[-1]>=0)
                    for name, value in zip(TERMS, tail, strict=True):
                        row["overnight_"+name] = value
                    rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "overnight.csv", index=False)
    frame[frame.lost_saving].to_csv(HERE / "reversals.csv", index=False)
    six = pd.read_csv(HERE.parent / "e330/six_conditions.csv")[["seed", "world"]]
    frame[frame.stage=="fit"].merge(six, on=["seed","world"]).to_csv(HERE / "six_conditions.csv", index=False)
    detail = pd.DataFrame(dates)
    detail.to_csv(HERE / "dates.csv", index=False)
    detail.groupby(["seed", "stage", "world", "arm", "phase"])[TERMS].mean().to_csv(HERE / "phases.csv")
    for arm, group in frame.groupby("arm"):
        extra = group[group.overnight_delivered>0]
        print(arm, "tail increases", len(extra), "actor larger", sum(extra.overnight_actor>extra.overnight_shield),
              "shield larger", sum(extra.overnight_actor<extra.overnight_shield))
    print(frame[frame.lost_saving].round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
