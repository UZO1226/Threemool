"""Aggregate matched daily differences, retaining separate world and split results."""
import csv
import numpy as np
from timing import HERE, OUT, base


def acceptable(x):
    return ((x[..., 0] >= 1) & (x[..., 1] <= .05) &
            (x[..., 2] <= 1860 / 432) & (x[..., 3] <= 720 / 432))


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    arms, tests, mechanism = [], [], []
    for world in ("raw", "refit"):
        for split, days in (("train", 108), ("dev", 34)):
            relative = {}
            shifts = {}
            for gate in (0, 1):
                for phase in (0, 1, -1):
                    with np.load(OUT / f"{world}_{split}_{gate}_{phase}.npz") as z:
                        a = z["metrics"].reshape(9, days, 5, 4)
                        if (gate, phase) == (0, 0):
                            reference = a
                            ids = z["day"], z["member"]
                        np.testing.assert_array_equal(ids[0], z["day"])
                        np.testing.assert_array_equal(ids[1], z["member"])
                        delta = a - reference
                        delta[..., 0] = 100 * (1 - a[..., 0] / reference[..., 0])
                        relative[gate, phase] = delta.mean(1)
                        if gate:
                            shifts[phase] = (base.metrics(z["trace"]) - base.metrics(z["flat"])).mean(0)
                    for group, by_member in (("clean", relative[gate, phase][0]),
                                             ("jitter", relative[gate, phase][1:].mean(0))):
                        mean = by_member.mean(0)
                        arms.append(dict(world=world, split=split, gate=gate, phase=phase, group=group,
                                         save_pct=mean[0], nh=mean[1], nh_minutes=mean[2], do_minutes=mean[3],
                                         members_pass=int(acceptable(by_member).sum()), mean_pass=int(acceptable(mean))))
            effects = [relative[1, p][1:] - relative[1, 0][1:] for p in (1, -1)]
            mean = np.mean(effects, axis=(0, 1, 2))
            robust = []
            row = dict(world=world, split=split, saving_change_pp=mean[0], nh_change=mean[1])
            for name, effect, phase in zip(("forward", "reverse"), effects, (1, -1)):
                nh = effect[..., 1]
                by_draw = nh.mean(1)
                by_member = nh.mean(0)
                row[name + "_draws_better"] = int((by_draw < 0).sum())
                row[name + "_members_better"] = int((by_member < 0).sum())
                robust.append((by_draw < 0).all() and (by_member < 0).sum() >= 3)
                mechanism.append(dict(world=world, split=split, phase=phase, nh_original_minus_flat=shifts[phase][1],
                                      gate_only_original_minus_flat=shifts[0][1],
                                      difference=shifts[phase][1] - shifts[0][1]))
            row["pass"] = int(mean[0] >= -.30 and mean[1] <= -.03 and all(robust))
            tests.append(row)
    write("arms.csv", arms)
    write("criteria.csv", tests)
    write("redistribution.csv", mechanism)


if __name__ == "__main__":
    main()
