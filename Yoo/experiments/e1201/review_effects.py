"""Reconstruct the within-cell contrasts requested during independent review."""
import numpy as np
import pandas as pd
from cross import ARMS, HERE, OUT, PREFIXES, dates, inference
import sys
sys.path.insert(0, str(HERE))
from verify import original_meter


def read_days(path, days, meter):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["days"], days)
        air = z["air"].reshape(len(days),5,95)
        states = z["states"].reshape(len(days),5,95,5)
        assert np.isfinite(air).all() and np.isfinite(states).all()
        return np.column_stack([air.sum(2).mean(1)*25/meter,
                                (states[:,:,:,0]>4).sum(2).mean(1)*15,
                                (states[:,:,:,2:]>2).any(3).sum(2).mean(1)*15])


def estimates(matrix, days):
    draws = inference(matrix,days,np.ones(len(days),bool))
    return np.stack([draws[0],*np.percentile(draws[1:],[2.5,97.5],axis=0)],axis=1)


def main():
    group, valid = dates(148)
    days = group[valid]
    meter = original_meter(days)
    cell, change = {}, {}
    for p in PREFIXES:
        for w in PREFIXES:
            for arm in ARMS:
                cell[p,w,arm] = np.stack([read_days(OUT/f"p{p}_m{w}_{arm}_{s}.npz",days,meter) for s in range(10,15)])
            change[p,w] = cell[p,w,ARMS[1]]-cell[p,w,ARMS[0]]
            print(p,w, "selection effect",estimates(change[p,w],days).round(3).tolist(),
                  "below recorded",np.mean(cell[p,w,ARMS[1]][:,:,0]<100))
    world = [cell[p,148,ARMS[1]]-cell[p,108,ARMS[1]] for p in PREFIXES]
    for diff in [*world,world[0]-world[1]]:
        print("world/interaction air",estimates(diff,days)[0].round(3))
    for w in PREFIXES:
        print("NH4 gain interaction",estimates(change[108,w]-change[148,w],days)[1].round(3))
        print("seed air / NH4 delta",(cell[108,w,ARMS[1]]-cell[148,w,ARMS[1]]).mean(1)[:,:2].round(2).tolist())
    ref = pd.read_csv(HERE.parent/"e139/replay.csv").query("prefix==148").set_index("day").loc[days]
    print("observed and replay means",ref[["observed_nh4_min","observed_do_min","replay_nh4_min","replay_do_min"]].mean().round(2).tolist())


if __name__=="__main__":
    main()
