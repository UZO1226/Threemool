"""Reconstruct the matched short control solely from the preceding study's day-only records."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e324"))
from control import STEPS, WORLDS, fit, join_history, replay, save_complete

PROJECT = "e326_joint_horizons"


def audit(root, compare_live):
    measurements = pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")["data"]
    @lru_cache(maxsize=None)
    def readings(day):
        obs = measurements.loc[day,["q_in","inf_s_nh"]].to_numpy(dtype=float)
        return np.asarray(obs[list(STEPS)]/[1000.,50.],dtype=np.float32)

    rows, physical = [], []
    for seed in range(10,15):
        original = root/"e324_interleaved_starts"/f"s{seed}"
        current = root/PROJECT/f"s{seed}"
        days, cost, volume = join_history(root,seed)
        x = np.stack([readings(d) for d in days])
        calendar = days.astype("datetime64[D]")
        for stage in ("fit","check"):
            with np.load(original/f"rules_{stage}.npz") as f:
                dates, reference = f["day"], f["interleaved"]
            with np.load(original/stage/"raw/interleaved.npz") as f:
                previous = f["code"][::5]
                np.testing.assert_array_equal(f["readings"], np.stack([readings(d) for d in dates]))
            old_rules, new_rules = {}, {}
            selected, encoded = [], []
            for i, d in enumerate(dates):
                start = np.datetime64(d)
                old = ((calendar<start)|(calendar>=start+np.timedelta64(7,"D"))
                       if stage=="fit" else np.ones(len(days),bool))
                new = np.r_[old[:-1]&old[1:], False]
                for keep, cache in ((old,old_rules),(new,new_rules)):
                    key = keep.tobytes()
                    if key not in cache:
                        cache[key] = fit(x[keep],cost[:,keep],volume[:,keep])["interleaved"]
                plan = new_rules[new.tobytes()]
                unchanged = old_rules[old.tobytes()]
                np.testing.assert_array_equal(unchanged.encode(),reference[i])
                pair = replay([unchanged,plan], np.stack([readings(d),readings(d)]))
                assert pair[0]==previous[i]
                rows.append(dict(seed=seed,stage=stage,day=d,previous=int(pair[0]),short=int(pair[1]),
                                 included=int(new.sum()),changed=bool(pair[0]!=pair[1])))
                selected.append(pair[1])
                encoded.append(plan.encode())
            if compare_live:
                with np.load(current/f"rules_{stage}.npz") as actual:
                    np.testing.assert_array_equal(actual["short"],encoded)
                for world in WORLDS:
                    with np.load(current/stage/world/"short.npz") as actual:
                        np.testing.assert_array_equal(actual["code"],np.repeat(selected,5))
            if stage=="fit":
                index = pd.Index(days).get_indexer(dates)
                assert (index >= 0).all()
                archived = pd.read_csv(root/"e325_overnight"/"physical.csv")
                old_metrics = archived.query("stage=='fit' and seed==@seed and method=='interleaved'").set_index(["world","horizon"])
                live = None
                if compare_live:
                    live = pd.read_csv(current/"metrics_fit.csv").query("method=='short'").set_index(["world","horizon"])
                cols = ["air","nh","do","mean_nh4","saving_pct"]
                for w,world in enumerate(WORLDS):
                    long_cost, long_volume = [], []
                    for d in dates:
                        with np.load(current/"training"/world/f"{d}.npz") as saved:
                            assert saved["day"].item()==d
                            np.testing.assert_array_equal(saved["member"],np.arange(5))
                            long_cost.append(saved["cost"][1].mean(axis=0))
                            long_volume.append(saved["volume"][1].mean())
                    hours = (("day",cost[w,index],volume[w,index]),("total",np.stack(long_cost),long_volume))
                    for h, library, neutral in hours:
                        for name, schedule in (("previous",previous),("short",selected)):
                            effects = library[np.arange(len(dates)),schedule].mean(axis=0)
                            pct = 100*effects[0]/np.mean(neutral)
                            values = [-effects[0],*effects[1:],pct]
                            ref = old_metrics if name=="previous" else live
                            if ref is not None:
                                np.testing.assert_allclose(values,ref.loc[(world,h),cols].to_numpy(float),atol=1e-9,rtol=0)
                            physical.append(dict(seed=seed,world=world,method=name,horizon=h,**dict(zip(cols,values)),
                                                 positive=bool(pct>0 and (effects[1:]<=[0,0,.05]).all())))
    choices = pd.DataFrame(rows)
    outcomes = pd.DataFrame(physical)
    save_complete(choices,root/PROJECT/"short_control_choices.csv")
    save_complete(outcomes,root/PROJECT/"short_control_fit.csv")
    print(choices.groupby("stage").changed.agg(["sum","size"]).to_string())
    print(outcomes.groupby(["method","seed"]).positive.all().groupby("method").sum().to_string())
    print(outcomes.groupby(["method","horizon"]).positive.sum().to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--compare-live",action="store_true")
    args = p.parse_args()
    audit(args.root,args.compare_live)
