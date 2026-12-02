"""Quantify the change in fixed-low training outcomes across prespecified cohorts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NAMES = ("air", "nh", "do", "mean_nh4")


def physical(trajectory):
    values = []
    for stop in (95, 120):
        air, nh, do = trajectory[:, :stop].transpose(2, 0, 1)
        values.append(np.column_stack((air.sum(axis=1)*.25, (nh>4).sum(axis=1)*15,
                                       (do>2).sum(axis=1)*15, nh.mean(axis=1))))
    return np.stack(values, axis=1)


def start(code):
    return np.where(code, 12+6*((code-1)//3), 120)


def calculate(root):
    rows = []
    control = pd.read_csv(HERE.parent / "e414" / "fixed.csv").query('stage=="fit" and choice==0').set_index(["seed","world","end"])
    for seed in range(10, 15):
        for world in ("raw", "refit"):
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"fit_{world}.npz") as f:
                day, member, code = f["day"], f["member"], f["code"]
                values = physical(f["paths"][0])
            with np.load(root/"e325_overnight"/f"s{seed}"/"fit"/world/"neutral.npz") as f:
                np.testing.assert_array_equal(f["day"], day)
                np.testing.assert_array_equal(f["member"], member)
                base = physical(np.stack([f[k] for k in ("air","nh4","max_do")], axis=-1))
            frozen = {k:[] for k in ("day","member","code","value","base")}
            for path in sorted((root/"e409_frozen_costs"/f"s{seed}"/world).glob("*.npz")):
                with np.load(path) as f:
                    for k in ("day","member","code"):
                        frozen[k].append(f[k])
                    frozen["value"].append(f["cost"][0])
                    frozen["base"].append(f["neutral"])
            d = {k:np.concatenate(v) for k,v in frozen.items()}
            narrow = np.isin(d["day"], day)
            assert len(set(d["day"])) == 83
            np.testing.assert_array_equal(d["day"][narrow], day)
            np.testing.assert_array_equal(d["member"][narrow], member)
            same = start(code) == start(d["code"][narrow])
            np.testing.assert_array_equal(base, d["base"][narrow])
            np.testing.assert_array_equal(values[same], d["value"][narrow][same])
            for cohort, days, codes, outcome, neutral in (
                ("historical12", day, code, values, base),
                ("frozen12", day, d["code"][narrow], d["value"][narrow], base),
                ("frozen83", d["day"], d["code"], d["value"], d["base"]),
            ):
                means = neutral.mean(axis=0)
                for j,(end, delta) in enumerate(zip((95,120),outcome.mean(axis=0)-means)):
                    pct = -100*delta[0]/means[j,0]
                    safe = bool((delta[1:]<=np.array([0.,0.,.05])+1e-9).all())
                    if cohort == "historical12":
                        ref = control.loc[(seed,world,end),["saving_pct",*NAMES]].to_numpy(float)
                        np.testing.assert_allclose(np.r_[pct,delta], ref, atol=1e-8, rtol=0)
                    rows.append(dict(seed=seed,world=world,cohort=cohort,end=end,days=len(set(days)),
                                     active_days=len(set(days[codes>0])),saving_pct=pct,safe=safe,half=safe and pct>=.5,
                                     **dict(zip(NAMES,delta))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    table = calculate(p.parse_args().root)
    table.to_csv(HERE/"training_baseline.csv", index=False)
    print(table.query("end==120").groupby("cohort").agg(saving_pct=("saving_pct","mean"),safe=("safe","sum"),half=("half","sum")))
