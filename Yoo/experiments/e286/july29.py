"""Trace the earlier preselected e284 episode across the three frozen controllers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(root):
    rel = Path("s10/check/raw")
    methods = (("e281_flow_memory", "baseline"), ("e283_water_feedback", "cumulative"),
               ("e284_prospective", "paired"), ("e284_prospective", "unconditional"),
               ("e285_reference_input", "both"), ("e285_reference_input", "ammonia"),
               ("e286_paired_profiles", "soft_actor"))
    with np.load(root / methods[0][0] / rel / "baseline.npz") as b:
        base_flow, base_nh, base_do = (b[k] for k in ("air", "nh4", "max_do"))
        day, member = b["day"], b["member"]
    date = day == "2021-07-29"
    case = date & (member == 3)
    selected, = np.flatnonzero(case)
    masks = (("episode", case), ("five_members", date), ("other_dates", ~date),
             ("full_check", np.ones(len(day), dtype=bool)))
    assert [int(mask.sum()) for _, mask in masks] == [1, 5, 55, 60]
    records = []
    for folder, method in methods:
        with np.load(root / folder / rel / f"{method}.npz") as a:
            for key, expected in (("day", day), ("member", member)):
                np.testing.assert_array_equal(a[key], expected)
            flow, nh, oxygen = (a[k] for k in ("air", "nh4", "max_do"))
            assert flow.shape == nh.shape == oxygen.shape == (60, 95)
            if method == "cumulative":
                reference = [a[k][selected] for k in ("air", "nh4", "max_do", "allowed")]
            if folder in ("e284_prospective", "e285_reference_input"):
                for k, expected in zip(("air", "nh4", "max_do", "allowed"), reference):
                    np.testing.assert_array_equal(a[k][selected], expected)
            for name, mask in masks:
                n = mask.sum()
                air = .25 * (flow[mask] - base_flow[mask]).sum() / n
                rows = dict(method=method, subset=name, trajectories=n, air_change_m3_day=air,
                            saving_pct=-100*air/(.25*base_flow[mask].sum()/n),
                            mean_nh4_change=(nh[mask]-base_nh[mask]).mean())
                for key, x, y, limit in (("nh4",nh,base_nh,4.), ("do",oxygen,base_do,2.)):
                    new, original = x[mask] > limit, y[mask] > limit
                    rows[key+"_new"] = int((new & ~original).sum())
                    rows[key+"_cleared"] = int((original & ~new).sum())
                    rows[key+"_minutes_change"] = 15*(rows[key+"_new"]-rows[key+"_cleared"])/n
                if name == "episode":
                    rows.update(air_at_28=flow[selected, 27], nh4_at_28=nh[selected, 27])
                records.append(rows)
    return pd.DataFrame(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(compare(args.root).to_csv(index=False), end="")
