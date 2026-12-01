"""Independently check stopping decisions and the alignment between physical metrics and bounds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stopping import MODES, PROJECT, STAGES, WORLDS, archived_fit
from profile_results import report
from verify_wait_targets import verify as verify_wait_targets


def decisions(mode, model, data):
    n = len(data["day"])
    result = np.zeros(n,dtype=int)
    high = np.zeros(n)
    for t,obs in enumerate(data["obs"]):
        z = np.column_stack([(obs.astype(float)-model["mu"][t])/model["sd"][t],np.ones(n)])
        if mode == "fixed":
            return np.full(n,model["fixed"].item())
        oracle = mode == "clairvoyant"
        values = data["delta"][t] if oracle else (z @ model["now"][t]).reshape(n,3,4)
        wait = z @ model["wait"][t]
        viable_wait = (wait[:,1] <= 0) & (wait[:,2] <= 0) & (wait[:,3] <= .05)
        minimum = np.maximum(0.,np.where(viable_wait,wait[:,0],0.)) if mode == "wait_value" else np.zeros(n)
        unused = (result == 0)
        for j in range(3):
            gain,nh,do,mean = values[:,j,:].T
            feasible = (nh <= 0) & (do <= 0) & (mean <= .05)
            # Preserve the earliest slot on score ties. The three candidates at that slot still compete.
            choose = feasible & (gain > minimum) & (gain > high)
            if not oracle:
                choose &= unused
            result[choose] = 3*t+j+1
            high[choose] = gain[choose]
    return result


def verify(root, seed):
    verify_wait_targets(root,seed)
    folder = root/PROJECT/f"s{seed}"
    bounds = pd.read_csv(folder/"bounds.csv").set_index(["stage","world"])
    assert len(bounds) == 8 and bounds.index.is_unique
    with np.load(folder/"model.npz") as f:
        model = dict(f)
    for stage in STAGES:
        for w in WORLDS:
            p = folder/stage/w
            if stage == "fit":
                data = archived_fit(root,seed,w)
            else:
                with np.load(p/"single_effects.npz") as f:
                    data = dict(f)
            for mode in MODES:
                expected = decisions(mode,model,data)
                with np.load(p/f"{mode}.npz") as f:
                    ids = f["profile"]
                    assert ((ids != 0).sum(axis=1) <= 1).all()
                    actual = ((ids != 0) * (3*np.arange(7)[None]+ids)).sum(axis=1)
                np.testing.assert_array_equal(actual,expected)
    report(root,[seed],STAGES,WORLDS,PROJECT,dict.fromkeys(MODES,PROJECT))
    metrics = pd.read_csv(folder/"metrics.csv")
    for m in metrics.itertuples():
        b = bounds.loc[(m.stage,m.world)]
        if m.method == "clairvoyant":
            np.testing.assert_allclose(m.saving_pct,b.pathwise_pct,rtol=0,atol=1e-9)
        assert m.saving_pct <= b.air_only_upper_pct + 1e-8
        if m.nh <= 0 and m.do <= 0 and m.mean_nh4 <= .05:
            assert m.saving_pct <= b.aggregate_upper_pct + 1e-8


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args = p.parse_args()
    seeds = [args.seed] if args.seed is not None else list(range(10,15))
    for seed in seeds:
        verify(args.root,seed)
    if args.seed is None:
        report(args.root,seeds,STAGES,WORLDS,PROJECT,dict.fromkeys(MODES,PROJECT))
