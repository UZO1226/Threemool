"""Check tied assignments, prices, and period constraints from the published programs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e581.verify import integrate


def run(root):
    keys = ["seed", "stage", "source", "mode"]
    bounds = pd.read_csv(HERE/"bounds.csv").set_index(keys)
    prices = pd.read_csv(HERE/"prices.csv").set_index(keys[:3])
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(keys+["world", "end"])
    assignments = pd.read_csv(HERE/"choices.csv")
    for (seed, stage), batch in assignments.groupby(keys[:2]):
        data, costs = [], []
        for world in ("raw", "refit"):
            folder = f"s{seed}"
            file = f"{stage}_{world}.npz"
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                off = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
            with np.load(root/"e570_accept_decline"/folder/file) as f:
                day, member, routes = [f[k] for k in ("day", "member", "routes")]
            with np.load(root/"e416_four_flow_choices"/folder/file) as f:
                paths = f["paths"]
            r = np.arange(len(day))
            for end in (95, 120):
                base = integrate(off, end)
                air, nh, do = np.moveaxis(paths[:, :, :end], -1, 0)
                total = np.stack((.25*air.sum(2), 15*(nh>4).sum(2), 15*(do>2).sum(2), nh.mean(2)), axis=-1)
                a, n, o = np.moveaxis(off[:, :end], -1, 0)
                neutral = np.stack((.25*a.sum(1), 15*(n>4).sum(1), 15*(o>2).sum(1), n.mean(1)), axis=-1)
                delta = total[routes, r]-neutral
                delta[...,0] *= 100/base[0]
                costs.append((delta-[-.5,0,0,.05])/[.5,15,15,.05])
            data.append((world, paths, off, routes))
        normalized = np.concatenate(costs, axis=-1)
        for (src, mode), rows in batch.groupby(keys[2:]):
            idx = (seed, stage, src, mode)
            p = rows.set_index(["day","member"]).loc[list(zip(day, member)), "program"].to_numpy()
            w = prices.loc[idx[:3]].to_numpy(float)
            value = normalized @ w
            if mode != "free":
                assert (value[p,r]-value.min(0) <= 1.01e-8).all()
            safe, least = True, np.inf
            for world, paths, off, routes in data:
                trace = paths[routes[p,r], r]
                for end in (95, 120):
                    base = integrate(off, end)
                    delta = integrate(trace, end)-base
                    saving = -100*delta[0]/base[0]
                    row = metrics.loc[(*idx, world, end)]
                    np.testing.assert_allclose(np.r_[delta, saving], row[["air","nh","do","mean_nh","saving"]].to_numpy(float), atol=1e-8, rtol=0)
                    safe &= (delta[1:] <= np.array([0.,0.,.05])+1e-9).all()
                    least = min(saving, least)
            assert safe==bounds.loc[idx,"water"] and (safe and least>=.5-1e-8)==bounds.loc[idx,"half"]
    for stage in ("fit","check"):
        selected = bounds.xs((stage,"target"), level=("stage","source"))
        for seed in selected.index.get_level_values("seed").unique():
            for metric in ("water","half"):
                assert selected.loc[(seed,"local"), metric] <= selected.loc[(seed,"ties"), metric] <= selected.loc[(seed,"free"), metric]
    print(len(metrics), "operating endpoints and all saved program assignments verified")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
