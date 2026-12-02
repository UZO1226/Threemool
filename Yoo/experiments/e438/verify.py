"""Check corrected candidate tails against independent closed-loop paths selected by other controllers."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify(root, seed):
    folder = f"s{seed}"
    dest = root / "e438_robust_flow_allocation" / folder
    hashes = []
    count = 0
    for stage in ("fit", "check"):
        for world in ("raw", "refit"):
            path = dest / f"{stage}_{world}.npz"
            with np.load(path) as block:
                for method in (("paired", "frozen83") if stage == "check" else ("paired",)):
                    other = root / "e437_paired_midnight" / folder / f"{stage}_{world}_{method}.npz"
                    policy = (root / "e433_matured_flow_planning" / folder / f"{stage}_{world}_paired.npz"
                              if method == "paired" else root / "e422_expanded_cost_policy" / folder / f"frozen83_{world}.npz")
                    with np.load(other) as applied, np.load(policy) as plan:
                        for k in ("day", "member"):
                            np.testing.assert_array_equal(block[k], applied[k])
                            np.testing.assert_array_equal(block[k], plan[k])
                        indices = np.searchsorted(block["masks"], plan["mask"])
                        np.testing.assert_array_equal(block["masks"][indices], plan["mask"])
                        for k in ("nh4", "water"):
                            np.testing.assert_array_equal(block[k][indices, np.arange(len(indices))], applied[k])
                            np.testing.assert_array_equal(block[f"neutral_{k}"], applied[f"neutral_{k}"])
                            count += len(indices)
            hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {folder}/{path.name}")
    assert count == 720
    (dest / "trajectories.sha256").write_text("\n".join(hashes) + "\n")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    if args.seed is not None:
        print(args.seed, verify(args.root, args.seed), "matched corrected paths")
    else:
        dirs = [args.root / "e438_robust_flow_allocation" / f"s{s}" for s in range(10, 15)]
        (HERE / "trajectories.sha256").write_text("".join((d / "trajectories.sha256").read_text() for d in dirs))
        summary = pd.read_csv(HERE / "bounds.csv").groupby("seed")[["original_pass", "robust_feasible"]].all()
        summary.to_csv(HERE / "by_seed.csv")
