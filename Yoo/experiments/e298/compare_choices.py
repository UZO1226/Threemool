"""Count paired historical schedule choices and trees that actually used the FCSRL score."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def compare(root):
    rows = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            p = root / f"s{seed}"
            with np.load(p / f"plans_{stage}.npz") as plan:
                days = plan["day"]
                codes = plan["decision_fcsrl"]
                splits = plan["decision_fcsrl_splits"]
                assert len(np.unique(days)) == len(days) == 12
                assert np.all((splits[:, 1] >= 0) & (splits[:, 1] <= splits[:, 0]))
                for control in ("decision_sensor", "prediction_fcsrl"):
                    other = plan[control]
                    for world in ("raw", "refit"):
                        for method, fixed in (("decision_fcsrl", codes), (control, other)):
                            with np.load(p / stage / world / (method + ".npz")) as trace:
                                np.testing.assert_array_equal(trace["code"], np.repeat(fixed, 5))
                                np.testing.assert_array_equal(trace["day"], np.repeat(days, 5))
                    rows.append(dict(seed=seed, stage=stage, control=control, days=len(days),
                                     changed=int((codes != other).sum()), active=int((codes > 0).sum()),
                                     control_active=int((other > 0).sum()),
                                     score_split_available_in_fitted_forest=int((splits[:, 1] > 0).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_results", type=Path)
    args = parser.parse_args()
    print(compare(args.project_results).to_csv(index=False), end="")
