"""Reconstruct eligible analogues from source records and verify executed policies."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("trace_verify", HERE.parent/"e446"/"verify.py")
trace_verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace_verify)
sys.path.insert(0,str(HERE.parent/"e440"))
import stable


def check(root, seed, records):
    folder = f"s{seed}"
    dest = root/"e447_influent_leaf_actions"/folder
    table = pd.read_csv(dest/"neighbors.csv", keep_default_na=False, float_precision="round_trip").set_index(
        ["stage","day","step","method"])
    frozen = pd.read_csv(root/"e444_two_sensor_flow"/folder/"rules.csv", keep_default_na=False,
                         float_precision="round_trip").set_index(["stage","day"])
    dates = []
    for f in (root/"e422_frozen_flow_branches"/folder/"raw").glob("batch_*.npz"):
        with np.load(f) as saved:
            dates.extend(saved["day"])
    history = np.unique(dates).astype("datetime64[D]")
    overlap = []
    for stage in stable.STAGES:
        days = frozen.loc[stage].index.to_numpy("datetime64[D]")
        blocked = set(np.r_[days-1,days,days+1])
        for (key, iso, step, method), row in table.iterrows():
            if stage != key:
                continue
            today = np.datetime64(iso)
            eligible = [str(d) for d in history if d+1 < today and d not in blocked]
            assert len(eligible) == row.eligible
            current = records[iso][step]
            np.testing.assert_allclose(current, [row.flow_scaled, row.ammonium_scaled], rtol=0, atol=1e-12)
            expected = eligible
            if len(eligible)>8:
                if method=="recent":
                    expected = eligible[-8:]
                else:
                    sd = np.stack([records[d][step] for d in eligible]).std(axis=0)
                    sd[sd<1e-8] = 1
                    expected = sorted(eligible,key=lambda d:sum(((current-records[d][step])/sd)**2))[:8]
            assert expected == ([] if not row.dates else row.dates.split(","))
            if method=="inflow":
                recent = table.loc[key,iso,step,"recent"].dates
                ref = set(recent.split(",")) if recent else set()
                overlap.append(dict(seed=seed, stage=stage, day=iso, available=len(eligible),
                                    shared=len(ref.intersection(expected)), used=len(expected)))
        for w in stable.WORLDS:
            cell = stable.load(root,seed,stage,w)
            with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{w}.npz") as original:
                code = original["code"]
            for method in ("recent","inflow"):
                ids = np.zeros(len(code),int)
                for i in np.flatnonzero(code):
                    day = cell.day[i]
                    step = 14+6*((code[i]-1)//3)
                    row = frozen.loc[stage,day]
                    action = table.loc[stage,day,step,method]
                    left = True
                    if row["first"] != "constant":
                        first = stable.FEATURES.index(row["first"])
                        x = cell.inputs[i,first]
                        if row["second"]:
                            second = stable.FEATURES.index(row["second"])
                            mean, sd = (np.array(json.loads(row[k])) for k in ("center","scale"))
                            x = (x-mean[first])/sd[first] + row.sign*(cell.inputs[i,second]-mean[second])/sd[second]
                        left = x<=row.threshold
                    ids[i] = action.left if left else action.right
                with np.load(dest/f"{stage}_{w}_{method}.npz") as live:
                    np.testing.assert_array_equal(ids, live["mask"])
    return overlap


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","endpoint"])
    raw = pd.read_pickle(args.root/"e139/main/prefix108/prepared/data.pkl")["data"]
    records = {str(d): (g[["q_in","inf_s_nh"]].to_numpy()/[1000.,50.]).astype(np.float32).astype(float)
               for d,g in raw.groupby(raw.index.date)}
    hashes, overlap = [], []
    for seed in range(10,15):
        overlap.extend(check(args.root,seed,records))
        hashes.extend(trace_verify.verify(args.root, args.root/"e447_influent_leaf_actions", seed,
                                          {"recent":"_recent","inflow":"_inflow"}, frame))
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")
    pd.DataFrame(overlap).to_csv(HERE/"matched_days.csv",index=False)
