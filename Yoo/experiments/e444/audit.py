"""Verify time-eligible scale estimates, stored projections, real choices and physical results."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e440"))
import stable


def train_inputs(root, seed):
    records, dates = [], []
    for world in stable.WORLDS:
        for path in sorted((root/"e422_frozen_flow_branches"/f"s{seed}"/world).glob("batch_*.npz")):
            with np.load(path) as data:
                rows = np.flatnonzero(data["code"])
                dates.extend(data["day"][rows].astype("datetime64[D]"))
                path0 = data["paths"][0]
                actions = data["actions"][0]
                for i in rows:
                    t = 14 + 6*((data["code"][i]-1)//3)
                    start, end = path0[i,[t-3,t-1],1:].astype(np.float32).astype(float)
                    records.append([*(end-start), .25*path0[i,t-2:t,0].sum(), *end, actions[i,1]-actions[i,0]])
    return np.array(dates), np.array(records)


def verify(root, seed):
    folder = f"s{seed}"
    dest = root/"e444_two_sensor_flow"/folder
    rules = pd.read_csv(dest/"rules.csv", float_precision="round_trip", keep_default_na=False).set_index(["stage","day"])
    expected = pd.read_csv(dest/"metrics.csv").set_index(["stage","world","method","correction","end"])
    train_days, samples = train_inputs(root, seed)
    records, hashes = [], []
    for stage in stable.STAGES:
        for w in stable.WORLDS:
            cell = stable.load(root, seed, stage, w)
            days = cell.day.astype("datetime64[D]")
            blocked = np.unique(np.r_[days-1,days,days+1])
            idx = np.zeros(len(days), dtype=int)
            for day in np.unique(days):
                row = rules.loc[stage, str(day)]
                mature = samples[(train_days+1<day) & ~np.isin(train_days, blocked)]
                center, scale = (np.array(json.loads(row[k])) for k in ("center","scale"))
                if len(mature):
                    verify_scale = mature.std(0)
                    verify_scale[verify_scale < 1e-8] = 1
                    np.testing.assert_allclose(center,mature.mean(0),rtol=1e-12,atol=1e-8)
                    np.testing.assert_allclose(scale,verify_scale,rtol=1e-12,atol=1e-8)
                else:
                    np.testing.assert_array_equal(center, np.zeros(6))
                    np.testing.assert_array_equal(scale, np.ones(6))
                active = (days==day) & np.isfinite(cell.inputs[:,0])
                if row["first"] == "constant":
                    idx[active] = row.left
                    continue
                first = stable.FEATURES.index(row["first"])
                x = cell.inputs[active,first]
                if row["second"]:
                    second = stable.FEATURES.index(row["second"])
                    x = (x-center[first])/scale[first] + row.sign*(cell.inputs[active,second]-center[second])/scale[second]
                idx[active] = np.where(x <= row.threshold,row.left,row.right)
            outcomes, traces = {}, {}
            for method in ("axis","projection"):
                path = dest/f"{stage}_{w}_{method}.npz"
                with np.load(path) as f:
                    np.testing.assert_array_equal(f["day"],cell.day)
                    np.testing.assert_array_equal(f["member"],cell.member)
                    masks, traces[method] = f["mask"], f["trace"]
                if method == "projection":
                    np.testing.assert_array_equal(masks, idx)
                else:
                    with np.load(root/"e439_direct_flow_rule"/folder/f"{stage}_{w}_sensor.npz") as orig:
                        np.testing.assert_array_equal(traces[method],orig["trace"])
                        np.testing.assert_array_equal(masks,orig["mask"])
                hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {folder}/{path.name}")
                indices = np.searchsorted(stable.MASKS,masks)
                d = cell.delta[np.arange(len(days)),indices].mean(axis=0)
                pct = -100*d[:,0]/cell.air_base
                for j,key in enumerate(stable.CONDITIONS):
                    end = 95 if key=="day" else 120
                    for corr in (("carry","nh4","water") if key=="day" else (key,)):
                        record = expected.loc[stage,w,method,corr,end]
                        np.testing.assert_allclose([*d[j],pct[j]],record[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),atol=1e-8,rtol=0)
                        assert record.half == (pct[j]>=.5-1e-9 and (d[j,1:]<=stable.LIMIT[1:]+1e-9).all())
                outcomes[method] = d,pct
            count = (traces["axis"] != traces["projection"]).any(axis=(1,2))
            diff = outcomes["projection"][0]-outcomes["axis"][0]
            savings = outcomes["projection"][1]-outcomes["axis"][1]
            for j,key in enumerate(stable.CONDITIONS):
                records.append(dict(seed=seed,stage=stage,world=w,endpoint=key, extra_saving_pct=savings[j],
                                    changed_paths=count.sum(),changed_dates=len(set(cell.day[count])),
                                    **dict(zip(("air","nh","do","mean_nh4"), diff[j]))))
    pd.DataFrame(records).to_csv(dest/"paired_contrasts.csv",index=False)
    (dest/"trajectories.sha256").write_text("\n".join(hashes)+"\n")
    print(seed,"verified training scales and eight complete runs",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is not None:
        verify(a.root,a.seed)
    else:
        dirs=[a.root/"e444_two_sensor_flow"/f"s{s}" for s in range(10,15)]
        pd.concat([pd.read_csv(d/"paired_contrasts.csv") for d in dirs]).to_csv(HERE/"paired_contrasts.csv",index=False)
        (HERE/"trajectories.sha256").write_text("".join((d/"trajectories.sha256").read_text() for d in dirs))
