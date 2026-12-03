"""Reconstruct temporal exclusions and all five policies' physical outcomes from logs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify(root):
    decisions = pd.read_csv(HERE/"decisions.csv")
    saved = pd.read_csv(HERE/"metrics.csv").set_index(["seed", "stage", "world", "method", "end"])
    assert len(decisions) == 980 and len(saved) == 200
    for (seed, stage, world), group in decisions.groupby(["seed", "stage", "world"]):
        folder = f"s{seed}"
        with np.load(root/"e570_accept_decline"/folder/f"{stage}_{world}.npz") as f:
            day, member, routes = (f[k] for k in ("day", "member", "routes"))
        dates = np.array(day, dtype="datetime64[D]")
        forbidden = set(np.r_[dates, dates+1, dates-1].tolist())
        row_index = {(d, m): r for r, (d, m) in enumerate(zip(day, member))}
        rows = []
        for record in group.itertuples():
            rows.append(row_index[record.day, record.member])
            for field in ("raw", "refit", "raw_recent", "refit_recent"):
                cell = getattr(record, field)
                if pd.isna(cell):
                    continue
                src = [np.datetime64(v.split("/")[0], "D") for v in cell.split()]
                assert len(src) == len(set(src)) <= 5
                assert all(d+1 < np.datetime64(record.day) and d.tolist() not in forbidden for d in src)
        assert len(set(rows)) == len(rows)
        with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
            paths = f["paths"]
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            ref = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
        for end in (95, 120):
            def costs(tr):
                a, h, o = np.moveaxis(tr[..., :end, :], -1, 0)
                return np.stack((a.sum(-1)*.25, (h>4).sum(-1)*15, (o>2).sum(-1)*15, h.mean(-1)), axis=-1)
            c, off = costs(paths), costs(ref)
            for method in ("keep", "recent", "local", "same_days", "shuffle"):
                chosen = c[routes[0], np.arange(len(day))].copy()
                for r, item in zip(rows, group.itertuples()):
                    if method == "shuffle":
                        labels = group.loc[group.day == item.day, "local"].tolist()
                    else:
                        labels = [getattr(item, method, 0)]
                    chosen[r] = np.mean([c[routes[i, r], r] for i in labels], axis=0)
                d = (chosen-off).mean(0)
                pct = -100*d[0]/off[:, 0].mean()
                line = saved.loc[(seed, stage, world, method, end)]
                np.testing.assert_allclose(np.r_[pct, d], line[["saving","air","nh","do","mean_nh"]].to_numpy(float), rtol=0, atol=1e-8)
                safe = (d[1:] <= np.array([0, 0, .05])+1e-9).all()
                assert safe == line.water and (safe and pct >= .5-1e-9) == line.half
    print("All 980 choices and 200 endpoint summaries verified.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
