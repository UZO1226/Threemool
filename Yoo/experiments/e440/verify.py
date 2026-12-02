"""Check the uncorrected threshold frontier with direct route-to-leaf membership."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stable import CONDITIONS, FEATURES, LIMIT, MASKS, PROJECT, STAGES, UNIT, WORLDS, load


def check(root, seed):
    cells = {(s, w): load(root, seed, s, w) for s in STAGES for w in WORLDS}
    expected = pd.read_csv(root / PROJECT / f"s{seed}" / "rules.csv").query("boundary=='carry' and method=='sensor'")
    for scope in ("fit", "check", "joint"):
        group = [c for (s, _), c in cells.items() if s == scope or scope == "joint"]
        optimum = None
        for f in range(len(FEATURES)):
            finite = np.unique(np.concatenate([c.inputs[np.isfinite(c.inputs[:, f]), f] for c in group]))
            # Include the constant schedules through identical left and right choices.
            candidates = finite[:-1] if len(finite)>1 else np.array([0.])
            for cut in candidates:
                deficits = []
                for c in group:
                    left = c.inputs[:, f] <= cut
                    d = c.delta[:, :, :2]
                    v = (d[left].sum(0)[:, None] + d[~left].sum(0)[None]) / len(left)
                    v[..., 0] *= 100/c.air_base[:2]
                    deficits.append((v-LIMIT)/UNIT)
                v = np.concatenate(deficits, axis=2)
                loss = np.maximum(0, v.max(axis=(2, 3))).round(10)
                air = v[..., 0].max(axis=2).round(10)
                val = loss.min()
                key = (val, air[loss == val].min())
                if optimum is None or key < optimum:
                    optimum = key
        row = expected.query("scope==@scope").iloc[0]
        np.testing.assert_allclose(optimum, (row.max_violation, 1-row.worst_saving_pct/.5), atol=2e-9, rtol=0)
    print(seed, "all nominal optima checked by direct physical route sums", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=10)
    a = p.parse_args()
    check(a.root, a.seed)
