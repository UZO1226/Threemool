"""Score candidate day forecasts under the same historical overnight costs and water gate."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e382"))
import weighted

value = weighted.value
MODES = ("hold", "exo", "allocation", "both")


def score(root, seeds, project, modes, out, control):
    decisions, metrics, estimates = [], [], []
    for seed in seeds:
        with np.load(root / "e324_interleaved_starts" / f"s{seed}" / "rules_check.npz") as schedule:
            dates = schedule["training_days"][:-1]
        x, y, scale, use = value.training(root, seed, dates)
        gain, mask, denom = weighted.training_scores(root, seed, dates)
        weights, _, _ = weighted.prices(gain, mask)
        for world in value.WORLDS:
            day, member, codes, arms = value.directions.load(root, seed, "check", world)
            starts = np.where(codes, 6*((codes-1)//3)+12, 120)
            with np.load(root / project / f"s{seed}" / (world+".npz")) as f:
                for field, data in (("day", day), ("member", member), ("code", codes)):
                    np.testing.assert_array_equal(f[field], data)
                projection = f["projections"]
            assert projection.shape == (len(day), len(modes), 4, 2) and np.isfinite(projection).all()
            features = value.features(arms["off"], starts)[:, use] / scale[use]
            trial = (np.arange(95) >= starts[:,None]) & (np.arange(95) < starts[:,None]+6)
            air = np.stack([arms[a][:,:95,0] for a in value.NAMES], axis=1)
            actual = .25*np.stack([(air*trial[:,None]).sum(-1), air.sum(-1)], axis=-1)
            actual -= actual[:,:1].copy()
            effect = projection - projection[:,:,:1]
            picks = np.zeros((len(day),len(modes)), int)
            for i in np.flatnonzero(codes):
                predicted = np.stack([value.estimate(s, c, features[i], True) for s,c in zip(x,y)])
                old_day = predicted[:,:,0,0] - predicted[:,:1,0,0]
                for j, mode in enumerate(modes):
                    table = predicted.copy()
                    table[...,0] += (effect[i,j,:,1] - old_day)[...,None]
                    picks[i,j] = weighted.choose(table, denom, weights)["learned"]
                    for a, arm in enumerate(value.NAMES[1:], 1):
                        estimates.append(dict(seed=seed, world=world, day=day[i], member=member[i], method=mode,
                                              arm=arm, expected_trial=effect[i,j,a,0], expected_day=effect[i,j,a,1],
                                              actual_trial=actual[i,a,0], actual_day=actual[i,a,1]))
            if control is not None:
                with np.load(root / "e388_day_forecast" / f"s{seed}" / (world+".npz")) as prev:
                    np.testing.assert_array_equal(picks[:,modes.index(control)], prev["picks"][:,2])
            for j, mode in enumerate(modes):
                key = dict(seed=seed, world=world, method=mode)
                choices = picks[:,j]
                selected = np.stack([arms[value.NAMES[a]][i] for i,a in enumerate(choices)])
                decisions.extend(dict(**key, day=d, member=m, choice=value.NAMES[a]) for d,m,a in zip(day,member,choices))
                for end in (95,120):
                    ref = value.physical(arms["off"],end)
                    diff = value.physical(selected,end)-ref
                    mean = diff.mean(0)
                    pct = -100*mean[0]/ref[:,0].mean()
                    safe = (mean[1:] <= [0.,0.,.05]).all()
                    metrics.append(dict(**key, end=end, saving_pct=pct, safe=safe, half=safe and pct>=.5,
                                        hurt_water=(diff[:,1:]>[0.,0.,.05]).any(1).sum(),
                                        **dict(zip(value.directions.old.scores.MEASURES,mean))))
    metrics = pd.DataFrame(metrics)
    if control is not None:
        keys = ["seed","world","end"]
        old = pd.read_csv(HERE.parent / "e388/metrics.csv").query("method=='day' and seed in @seeds").set_index(keys)
        new = metrics.query("method==@control").set_index(keys)
        cols = old.columns.drop("method")
        pd.testing.assert_frame_equal(new[cols].sort_index(),old[cols].sort_index(),atol=1e-8,rtol=0)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(estimates).to_csv(out/"forecast_errors.csv",index=False)
    pd.DataFrame(decisions).to_csv(out/"decisions.csv",index=False)
    metrics.to_csv(out/"metrics.csv",index=False)
    metrics.groupby(["method","seed"]).half.all().to_csv(out/"by_seed.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=range(10,15), default=list(range(10,15)))
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    if args.out.resolve()==HERE and sorted(args.seeds)!=list(range(10,15)):
        p.error("Canonical results require every seed")
    score(args.root, args.seeds, "e390_realized_drivers", MODES, args.out, "hold")
