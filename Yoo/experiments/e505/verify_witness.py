"""Decode whether a third nominal high preserved or exceeded the FCSRL request."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def audit(root):
    w = pd.read_csv(HERE / "witness.csv").query("cap==3")
    data = []
    for (seed, stage, world), group in w.groupby(["seed", "stage", "world"]):
        with np.load(root / "e416_four_flow_choices" / f"s{seed}" / f"{stage}_{world}.npz") as f:
            day, member, actions, paths, code = (f[k] for k in ("day", "member", "actions", "paths", "code"))
        row_ids = {(d, m): i for i, (d, m) in enumerate(zip(day, member))}
        for r in group.itertuples():
            mask = int(r.mask)
            if mask.bit_count() != 3:
                continue
            i = row_ids[r.day, r.member]
            if not code[i]:
                continue
            last = mask.bit_length()-1
            prefix = mask ^ (1 << last)
            node = (1 << last)-1 + prefix
            low, high, _, _, base = actions[node, i]
            assert low == base or high == base
            step = 14 + 6*((code[i]-1)//3) + last
            np.testing.assert_array_equal(paths[mask, i, :step], paths[prefix, i, :step])
            assert paths[mask, i, step, 0] == high and paths[prefix, i, step, 0] == low
            equivalent = any(np.array_equal(paths[m, i], paths[mask, i]) for m in range(16)
                             if m%2 == r.parent%2 and m.bit_count() <= 2)
            kind = "same" if low == high else ("hold" if high == base else "increase")
            data.append(dict(seed=seed, stage=stage, world=world, day=r.day, member=r.member,
                             mask=mask, slot=last+1, low=low, high=high, base=base,
                             third=kind, old_trace=equivalent))
    pd.DataFrame(data).to_csv(HERE / "third_delivery.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
