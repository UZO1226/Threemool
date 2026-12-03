"""Check archived donors, sequential decisions, normalization, and endpoint metrics."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e541.dose import program
from e581.verify import integrate


def verify(root):
    records = pd.read_csv(HERE/"decisions.csv")
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(["seed", "stage", "world", "method", "end"])
    fits = pd.read_csv(HERE/"weights.csv")
    weights = fits[[f"w{i}" for i in range(16)]].to_numpy()
    assert weights.min() >= -1e-8
    np.testing.assert_allclose(weights.sum(1), 1., atol=1e-8)
    for (seed, stage, world), group in records.groupby(["seed", "stage", "world"]):
        folder = f"s{seed}"
        day, member, _, _, state, original, _ = program(root, folder, stage, world)
        dates = np.unique(day.astype("datetime64[D]"))
        blocked = set(np.r_[dates-1, dates, dates+1])
        for record in group.drop_duplicates(["day", "donors"]).itertuples():
            for model in record.donors.split("|"):
                used = [np.datetime64(d.split("/")[0]) for d in model.split(",")]
                assert 1 <= len(used) <= 5 and len(set(used)) == len(used)
                assert max(used)+1 < np.datetime64(record.day) and set(used).isdisjoint(blocked)
        with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
            paths = f["paths"]
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            neutral = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
        for method, decisions in group.groupby("method"):
            logs = decisions.set_index(["day", "member", "slot"])
            masks = original.copy()
            assert len(logs) == 3*np.count_nonzero(state["neighbors"])
            for r in np.flatnonzero(state["neighbors"]):
                prefix = int(state["at45"][r])%2
                for slot in (1, 2, 3):
                    row = logs.loc[day[r], member[r], slot]
                    assert row.prefix == prefix and row.plan%(1 << slot) == prefix
                    assert (int(row.plan)^int(state["parent"][r])).bit_count() <= 2 and int(row.plan).bit_count() <= 3
                    prefix = row.plan%(2 << slot)
                masks[r] = prefix
            for end in (95, 120):
                base = integrate(neutral, end)
                diff = integrate(paths[masks, np.arange(len(day))], end)-base
                saving = -100*diff[0]/base[0]
                entry = metrics.loc[seed, stage, world, method, end]
                np.testing.assert_allclose(np.r_[diff, saving], entry[["air","nh","do","mean_nh","saving"]].to_numpy(float), atol=1e-8, rtol=0)
                safe = (diff[1:] <= np.array([0., 0., .05])+1e-9).all()
                assert safe == entry.water and (safe and saving >= .5-1e-9) == entry.half
    assert len(metrics) == 120
    print(len(records), "decisions,", len(fits), "price fits, and 120 endpoints verified")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
