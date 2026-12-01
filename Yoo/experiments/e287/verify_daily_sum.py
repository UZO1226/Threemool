"""Verify that local full-horizon branch costs reconstruct each day of the frozen visiting policy."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def measured(trace, start=0, stop=None):
    s = slice(start, stop)
    nh = trace["nh4"][:, s]
    return np.column_stack([.25 * trace["air"][:, s].sum(axis=1), 15 * (nh > 4).sum(axis=1),
                            15 * (trace["max_do"][:, s] > 2).sum(axis=1), nh.sum(axis=1)])


def check(root, seed, world):
    rel = Path(f"s{seed}") / "fit" / world
    paths = (root / "e287_daily_profile_costs" / f"s{seed}" / f"training_{world}_visited.npz",
             root / "e286_paired_profiles" / rel / "soft_actor.npz",
             root / "e281_flow_memory" / rel / "baseline.npz")
    with np.load(paths[0]) as candidate, np.load(paths[1]) as policy, np.load(paths[2]) as base:
        for key in ("day", "member"):
            np.testing.assert_array_equal(policy[key], base[key])
            np.testing.assert_array_equal(candidate[key], np.tile(policy[key], 7))
        n = len(policy["day"])
        ids = policy["profile"].T
        assert ids.shape == (7, n)
        starts = np.arange(7) * 12
        np.testing.assert_array_equal(candidate["step"], np.repeat(starts, n))
        costs = candidate["day_cost"].reshape(7, n, 4, 4)
        neutral = costs[:, :, 0]
        chosen = costs[np.arange(7)[:, None], np.arange(n), ids]
        np.testing.assert_allclose(neutral[0], measured(base), rtol=0, atol=1e-9)
        actual = measured(policy) - measured(base)
        reconstructed = (chosen - neutral).sum(axis=0)
        np.testing.assert_allclose(reconstructed, actual, rtol=0, atol=1e-9)
        # After the final choice, the last eleven transitions use the neutral rule.
        for j, start in enumerate(starts):
            next_neutral = neutral[j+1] if j+1 < len(starts) else measured(policy, 84)
            np.testing.assert_allclose(chosen[j], measured(policy, start, start+12) + next_neutral,
                                       rtol=0, atol=1e-9)
        return dict(seed=seed, world=world, episodes=n, decisions=n*len(starts),
                    **dict(zip(("max_volume_error", "max_nh_minutes_error", "max_do_minutes_error",
                                "max_nh_sum_error"), np.abs(reconstructed - actual).max(axis=0))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(pd.DataFrame([check(args.root, s, w) for s in range(10, 15) for w in ("raw", "refit")])
          .to_csv(index=False), end="")
