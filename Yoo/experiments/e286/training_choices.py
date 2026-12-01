"""Measure what each fitted head selects at the original matched training states."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from profiles import METHODS, WORLDS, choose, features


def summarize(root, seed):
    folder = root / "e286_paired_profiles" / f"s{seed}"
    with np.load(folder / "targets.npz") as target:
        rows = []
        for world in WORLDS:
            select = target["world"] == world
            with np.load(folder / f"training_{world}.npz") as data:
                for key in ("world", "day", "member", "step"):
                    np.testing.assert_array_equal(target[key][select], data[key])
                costs = data["outcomes"]
                differences = costs - costs[:, :1]
                eligible = target["eligible"][select]
                best = target["soft"][select].argmax(axis=1)
                local = np.arange(len(costs))
                for method in METHODS:
                    with np.load(folder / f"head_{method}.npz") as head:
                        choices = choose(head, features(data, method))
                    delta = differences[local, choices]
                    changed = choices != 0
                    selected_ok = eligible[local, choices]
                    rows.append(dict(seed=seed, world=world, method=method, states=len(local),
                                     with_opportunity=int(eligible[:, 1:].any(axis=1).sum()),
                                     adjusted=int(changed.sum()), adjusted_eligible=int((changed & selected_ok).sum()),
                                     adjusted_ineligible=int((~selected_ok).sum()),
                                     neutral_with_opportunity=int((~changed & (best != 0)).sum()),
                                     matches_best=int((choices == best).sum()),
                                     states_with_longer_nh_exceedance=int((delta[:,1] > 0).sum()),
                                     states_with_longer_do_exceedance=int((delta[:,2] > 0).sum()),
                                     mean_nh_over_limit=int((delta[:,3] > .05).sum()),
                                     no_savings_when_adjusted=int((changed & (delta[:,0] >= 0)).sum())))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10,15))
    args = parser.parse_args()
    print(pd.DataFrame(summarize(args.root, args.seed)).to_csv(index=False), end="")
