"""Compare full versus ammonia-only reference signals in the specified late refit case."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def first_difference(x, y):
    positions = np.flatnonzero(x != y)
    return int(positions[0]) if positions.size else len(x)


def compare(root, seed):
    folder = root / "e285_reference_input" / f"s{seed}"
    location = folder / "late" / "refit"
    rows = []
    with np.load(location/"both.npz") as x, np.load(location/"ammonia.npz") as y:
        keys = ("day", "member", "allowed", "air", "nh4", "max_do", "used_nh4", "used_do")
        a, b = ({k: f[k] for k in keys} for f in (x, y))
    for key in ("day", "member", "used_nh4"):
        np.testing.assert_array_equal(a[key], b[key])
    keep = (a["day"] >= "2021-10-21") & (a["day"] <= "2021-11-09")
    selected = np.flatnonzero(keep)
    assert len(selected) == 100
    for i in selected:
        t = first_difference(a["allowed"][i], b["allowed"][i])
        first_flow = first_difference(a["air"][i], b["air"][i])
        for key in ("air", "nh4", "max_do"):
            np.testing.assert_array_equal(a[key][i,:t], b[key][i,:t])
        row = dict(seed=seed, day=a["day"][i], member=a["member"][i],
                   differing_decisions=int((a["allowed"][i] != b["allowed"][i]).sum()),
                   differing_flows=int((a["air"][i] != b["air"][i]).sum()),
                   air_difference_m3=.25*(a["air"][i]-b["air"][i]).sum(),
                   nh4_minutes_difference=15*((a["nh4"][i]>4).sum()-(b["nh4"][i]>4).sum()),
                   do_minutes_difference=15*((a["max_do"][i]>2).sum()-(b["max_do"][i]>2).sum()),
                   mean_nh4_difference=(a["nh4"][i]-b["nh4"][i]).mean())
        if t < 95:
            observed = int((a["max_do"][i,:t].astype(np.float32)>2.).sum())
            row.update(first_different_decision=t+1, previous_measured_do_exceedances=observed)
            for name, data in (("both",a), ("ammonia",b)):
                allowed = bool(data["allowed"][i,t])
                ref = int((data["used_do"][i,:t]>2.).sum())
                assert allowed == (observed <= ref)
                row[name+"_previous_reference_do_exceedances"] = ref
                row[name+"_allows_at_split"] = allowed
                row[name+"_air_at_decision_split"] = data["air"][i,t]
        if first_flow < 95:
            row.update(first_different_flow=first_flow+1, both_first_different_air=a["air"][i,first_flow],
                       ammonia_first_different_air=b["air"][i,first_flow])
        rows.append(row)
    f = pd.DataFrame(rows)
    m = pd.read_csv(folder/"metrics.csv").query("stage == 'late' and world == 'refit'").set_index("method")
    delta = (
        m.loc["both", ["air","nh","do","mean_nh4"]].to_numpy(float)
        - m.loc["ammonia", ["air","nh","do","mean_nh4"]].to_numpy(float))
    np.testing.assert_allclose(f[["air_difference_m3","nh4_minutes_difference","do_minutes_difference",
                                  "mean_nh4_difference"]].mean(), delta, atol=1e-9, rtol=0)
    return f


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    print(compare(args.root, args.seed).to_csv(index=False), end="")
