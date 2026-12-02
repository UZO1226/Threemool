"""Check that later inflow observations do not alter earlier choices or water states."""
import argparse
from pathlib import Path

import numpy as np

from tracking import HistoricalStudy, PROJECT, floors, load_plans, observer, scalings, simulate


def check(root):
    study=HistoricalStudy(10,root/PROJECT)
    dates=study.dates["fit"]
    rules=load_plans(root,10,"fit",dates)
    units=scalings(study,"fit",dates)
    levels,_,_=floors(study,"fit",dates)
    model=observer(root)
    boundary=50
    with np.load(study.out/"fit/raw/joint.npz") as f:
        expected=dict(f)
    assert (expected["choice"][:,:boundary]>=0).any() and (expected["choice"][:,boundary:]>=0).any()
    for day in dates:
        # These in-memory inflow records are private to this verification process.
        exo=study.days[day]["exo"].copy()
        exo[boundary:,0]*=1.2
        study.days[day]["exo"]=exo
    actual=simulate(study,"raw",dates,rules,levels,units,model,"joint")
    for k in ("choice","options","air","nh4","max_do"):
        np.testing.assert_array_equal(actual[k][:,:boundary],expected[k][:,:boundary])
    assert np.any(actual["options"][:,boundary:] != expected["options"][:,boundary:])
    print("Future inflow variation preserved earlier choices, forecasts, supply and water; later option scores changed.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    check(p.parse_args().root)
