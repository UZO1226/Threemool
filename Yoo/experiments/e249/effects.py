"""Descriptive joint air and threshold outcomes at the selected decision."""
import numpy as np
import pandas as pd
from data import HERE, OUT, load, p
from probe import ARMS, relative


def summarize():
    rows = []
    for world in ("raw", "refit"):
        d = load(world, "dev")
        ref = d["ref"]
        ix = np.arange(len(ref))
        outcomes = relative(d["outcome"][ix, :, d["member"]], ref)
        for seed in range(-1, 8):
            if seed == -1:
                scores = dict(direct=d["direct"], oracle=outcomes)
            else:
                with np.load(OUT/f"probe_{world}_{seed}.npz") as z:
                    scores = {arm:z[arm][:, :, [0, 1, 1, 2]] for arm in ARMS}
            for arm, score in scores.items():
                act = p.choose(score, ref)
                air, mean_nh, nh_min, do_min = outcomes[ix, act].T
                rows.append(dict(world=world, arm=arm, seed=seed, n=len(ix),
                                 changed=(act != ref).sum(), mean_nh_min=nh_min.mean(),
                                 nh_increase=(mean_nh > 1e-10).sum(), do_time_increase=(do_min > 0).sum(),
                                 joint=((air < -1e-10) & (nh_min <= 0) & (do_min <= 0)).sum()))
    pd.DataFrame(rows).to_csv(HERE/"selected.csv", index=False)


if __name__ == "__main__":
    summarize()
