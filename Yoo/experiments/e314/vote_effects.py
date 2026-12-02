"""Paired contributions of added and changed interventions to the total operated difference."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import voting  # Registers the existing experiment modules used by run_load.
from run_load import WORLDS, read_tables, save_complete
from prescribe import by_date


def audit(root):
    out = root / "e314_temporal_votes"
    choices = pd.read_csv(out / "vote_counts.csv")
    metrics = pd.read_csv(out / "historical_metrics.csv")
    fields = ["saving_pct", "nh", "do", "mean_nh4"]
    rows = []
    for (seed, stage), d in choices.groupby(["seed", "stage"]):
        history = by_date(read_tables(root, seed, stage, False))
        np.testing.assert_array_equal(d.day.to_numpy(), history["day"])
        a, b = d.cumulative.to_numpy(), d.same_clock.to_numpy()
        effects = history["cost"][:, np.arange(len(d)), a] - history["cost"][:, np.arange(len(d)), b]
        added = (a != 0) & (b == 0)
        changed = (a != b) & (b != 0)
        assert not ((a == 0) & (b != 0)).any()
        for wi, world in enumerate(WORLDS):
            g = metrics[(metrics.seed == seed) & (metrics.stage == stage) & (metrics.world == world)].set_index("method")
            norm = np.array([100 / history["volume"][wi].sum(), *([1/len(d)]*3)])
            total = np.zeros(4)
            for name, mask in (("added", added), ("changed", changed)):
                contribution = effects[wi, mask].sum(axis=0) * norm
                rows.append(dict(seed=seed, stage=stage, world=world, subset=name, days=mask.sum(),
                                 **dict(zip(fields, contribution, strict=True))))
                total += contribution
            np.testing.assert_allclose(total, (g.loc["cumulative", fields] - g.loc["same_clock", fields]).to_numpy(float),
                                       atol=1e-8, rtol=0)
    save_complete(pd.DataFrame(rows), out / "vote_effects.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
