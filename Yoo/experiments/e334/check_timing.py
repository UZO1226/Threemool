"""Perturb the privileged reference after midnight and verify the preceding physical path."""
import argparse
from pathlib import Path

import numpy as np

from recovery import HistoricalStudy, PROJECT, floors, load_plans, simulate


def check(root):
    study = HistoricalStudy(10, root/PROJECT)
    dates = study.dates["check"]
    plans = load_plans(root, 10, "check", dates)
    levels, _, _ = floors(study, "check", dates)
    cell = Path("s10/check/refit")
    with np.load(root/"e333_command_balance"/cell/"neutral.npz") as commands:
        reference = {"actor": commands["commands"][:, :, 0]}
    with np.load(root/"e325_overnight"/cell/"neutral.npz") as water:
        reference.update({k: water[k] for k in ("nh4", "max_do")})
    with np.load(root/PROJECT/cell/"known.npz") as saved:
        initial = dict(saved)
    cutoff = 103
    reference["actor"][:, cutoff:] = 0.
    reference["nh4"][:, cutoff:] = 15.
    reference["max_do"][:, cutoff:] = 5.
    changed = simulate(study, "refit", dates, plans, levels, None, "known", reference)
    for key in ("air","nh4","max_do","request","cap","eligible","ref_nh","ref_do"):
        np.testing.assert_array_equal(changed[key][:, :cutoff], initial[key][:, :cutoff])
    np.testing.assert_array_equal(changed["eligible"][:, cutoff], initial["eligible"][:, cutoff])
    assert np.any(initial["request"][:, cutoff:] != changed["request"][:, cutoff:])
    print("Verified pre-change physical path, budget timing and a subsequent request change.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(p.parse_args().root)
