"""Read measured flows and water independently from the logged feature construction."""
import numpy as np
import pandas as pd


def allowed_action(rule, state, parent, prefix, slot):
    valid = [m for m in range(16) if m.bit_count() <= 3 and
             (m ^ parent).bit_count() <= 2 and m % (1 << slot) == prefix]
    bit = (parent >> slot) & 1
    if rule < 2:
        bit = rule
    elif state[rule-2] != 0:
        bit = int(state[rule-2] > 0)
    if not any((m >> slot) & 1 == bit for m in valid):
        bit = 1 - bit
    return prefix | (bit << slot)


def audit(root, log):
    output = []
    for (seed, stage, world), group in log.groupby(["seed", "stage", "world"]):
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            rows = {(d, m): i for i, (d, m) in enumerate(zip(f["day"], f["member"]))}
            paths = f["paths"]
        for method, decisions in group.groupby("method"):
            used = decisions[decisions.neighbors > 0]
            changes = {2: 0, 3: 0}
            for d in used.itertuples():
                row = rows[d.day, d.member]
                air, nh, do = paths[d.chosen, row].T
                nh, do = [v.astype(np.float32).astype(float) for v in (nh, do)]
                t = d.step
                def water_change(i, air_change):
                    return (nh[i] - nh[i-1], do[i-1] - do[i], air_change)
                initial = water_change(t-1, air[t-3:t-1].mean()-air[t-1])
                for slot, rule, mask in ((2, d.rule60, d.at60), (3, d.rule75, d.chosen)):
                    j = t + slot - 2
                    new = water_change(j, air[j-1] - air[j])
                    prefix = mask % (1 << slot)
                    previous = allowed_action(rule, initial, d.parent, prefix, slot)
                    expected = allowed_action(rule, initial if method == "stale" else new,
                                              d.parent, prefix, slot)
                    assert expected == mask % (2 << slot)
                    changes[slot] += paths[previous, row, j+1, 0] != air[j+1]
            if method in ("fixed", "stale"):
                assert not any(changes.values())
            output.append(dict(seed=seed, stage=stage, world=world, method=method, eligible=len(used),
                               flow60=int(changes[2]), flow75=int(changes[3])))
    return pd.DataFrame(output)
