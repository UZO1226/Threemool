"""Measure recorded-air savings and water outcomes on paired dates and model members."""
import argparse
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e30"))
from darrow_env import load_days
KEYS = ["air", "nh", "do"]


def daily(path, dates, low, floor, enforced):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["day"], np.repeat(dates, 5))
        np.testing.assert_array_equal(z["member"], np.tile(range(5), len(dates)))
        air, nh, do = [z[k] for k in ("air", "nh4", "max_do")]
        assert all(a.shape == (5*len(dates), 95) and np.isfinite(a).all() for a in (air, nh, do))
        clipped = np.zeros_like(air, bool)
        extra = np.zeros_like(air)
        if "requested" in z:
            requested = z["requested"]
            target = np.maximum(requested, floor) if enforced else requested
            np.testing.assert_allclose(air, target, atol=1e-8, rtol=0)
            clipped = target > requested + 1e-7
            extra = target - requested
        df = pd.DataFrame(dict(day=z["day"], air=air.sum(1)*.25, nh=(nh>4).sum(1)*15,
                               do=(do>2).sum(1)*15, below_min=(air<low-1e-7).mean(1)*100,
                               zero=(air<1e-8).mean(1)*100, clipped=clipped.mean(1)*100,
                               direct=extra.sum(1)*.25))
        return df.groupby("day").mean()


def run(root):
    splits, days = load_days(root/"e139/main/prefix108/prepared/data.pkl")
    historic = np.concatenate([days[d]["air"] for d in splits["train"]])
    low, floor = np.quantile(historic, [0, .01])
    frames, rows = [], []
    ref = pd.read_csv(HERE.parent/"e207/replay.csv").set_index(["model", "day"])
    for split, model in product(("fit", "early"), ("raw", "refit")):
        out = root/f"e217/{split}/{model}"
        if split == "fit":
            dates = pd.read_csv(HERE.parent/"e214/dates.csv")
        else:
            dates = pd.read_csv(HERE.parent/"e211/dates.csv").query("prefix==108")
        ds = list(dates.day)
        assert ds == splits["train" if split == "fit" else "val"]
        group = dict(all=ds, replay=list(dates.loc[dates.replay_free, "day"]))
        observed = []
        for d in ds:
            state = days[d]["state"][1:]
            observed.append([days[d]["air"][:-1].sum()/4, 15*(state[:,0]>4).sum(),
                             15*(state[:,2:].max(1)>2).sum()])
        obs = pd.DataFrame(observed, columns=KEYS, index=pd.Index(ds,name="day"))
        record = daily(out/"record/record.npz", ds, low, floor, False)
        clipped = daily(out/"record/record_floor.npz", ds, low, floor, True)
        np.testing.assert_allclose(record.air, obs.air, atol=1e-7, rtol=0)
        np.testing.assert_allclose(record[["nh","do"]], ref.loc[model].loc[ds,["nh","do"]], atol=1e-7)
        np.testing.assert_allclose(obs[["nh","do"]], ref.loc[model].loc[ds,["obs_nh","obs_do"]])
        def save(frame, seed, policy, mode):
            frames.append(frame.reset_index().assign(split=split, model=model, seed=seed, arm=policy, mode=mode))
        save(obs, -1, "observed", "native")
        save(record, -1, "record", "native")
        save(clipped, -1, "record", "floor")
        for seed in range(10,15):
            cell = f"{model}/p108_s{seed}"
            archive = ({"actor": f"e214/{model}/s{seed}/actor", "rule": f"e214/{model}/s{seed}/two_sided"}
                       if split == "fit" else {"actor": f"e199/{cell}/actor_1000",
                                                "rule": f"e211/{cell}/rule_40_250_1",
                                                "shield": f"e201/{cell}/shield_actor_1000"})
            for arm, native in archive.items():
                old = daily(root/(native+".npz"), ds, low, floor, False)
                new = daily(out/f"s{seed}/{arm}.npz", ds, low, floor, True)
                save(old, seed, arm, "native")
                save(new, seed, arm, "floor")
                for subset, keep in group.items():
                    a, b, c, cf = [d.loc[keep].mean() for d in (old,new,record,clipped)]
                    before, after = 1-a.air/c.air, 1-b.air/c.air
                    row = dict(split=split, model=model, seed=seed, arm=arm, subset=subset,
                               native_saving_pct=100*before, floor_saving_pct=100*after,
                               halved=before>0 and after<=.5*before+1e-12,
                               retained=after>=.30-1e-12 and b.nh<=c.nh+1e-7 and b["do"]<=c["do"]+1e-7,
                               air30=after>=.30-1e-12, nh_ok=b.nh<=c.nh+1e-7, do_ok=b["do"]<=c["do"]+1e-7)
                    for prefix, mean in (("native",a), ("floor",b), ("record",c), ("record_floor",cf)):
                        row.update({prefix+"_"+k: v for k,v in mean.items()})
                    rows.append(row)
    table = pd.DataFrame(rows)
    keys = ["split","subset","arm"]
    flags = ["halved","retained","air30","nh_ok","do_ok"]
    counts = table.groupby([*keys,"seed"])[flags].all().groupby(keys).sum().reset_index()
    for name,data in (("daily",pd.concat(frames)),("pairs",table),("decisions",counts)):
        data.to_csv(root/f"e217/{name}.csv",index=False)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
