"""Reconstruct every table entry from individual trajectories and the original air meters."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd

from cross import ARCHIVE, ARMS, HERE, OUT, PREFIXES, TABLES
from support import SOURCE


def original_meter(days):
    volumes = {day: [] for day in days}
    with SOURCE.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            day = row["DATETIME"].split()[0]
            if day > days[-1]:
                break
            if day in volumes:
                volumes[day].append(sum(float(row[f"Q_air_{zone}"]) for zone in range(1,6)))
    assert all(len(v)==96 for v in volumes.values())
    return np.array([sum(volumes[d][:95])/4 for d in days])


def main():
    group = json.loads((ARCHIVE/"prefix148/prepared/manifest.json").read_text())["val"]
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    banned = set(split["val"] + split["test"])
    for i in (21,49,77,105,133,161):
        banned.update(split["train"][i:i+7])
    days = [d for d in group if d not in banned]
    assert len(days)==33 and all(d>split["train"][147] for d in days)
    volume = original_meter(days)
    levels = pd.read_csv(TABLES/"levels.csv").set_index(["policy","model","arm"])
    deltas = pd.read_csv(TABLES/"contrasts.csv").set_index(["model","arm"])
    offsets = (np.array(days, dtype="datetime64[D]")-np.datetime64(days[0])).astype(int)
    span = offsets[-1]+1
    for world in PREFIXES:
        for arm in ARMS:
            blocks = []
            for policy in PREFIXES:
                rows = []
                for seed in range(10,15):
                    with np.load(OUT/f"p{policy}_m{world}_{arm}_{seed}.npz") as z:
                        np.testing.assert_array_equal(z["days"],days)
                        air = z["air"].reshape(33,5,95)
                        state = z["states"].reshape(33,5,95,5)
                        assert np.isfinite(state).all() and (air>=0).all() and (air<=9000).all()
                        nh = state[:,:,:,0]>4
                        do = np.logical_or.reduce(state[:,:,:,2:]>2, axis=3)
                        rows.append(np.column_stack([air.mean((1,2))*23.75,
                                                     nh.mean((1,2))*1425, do.mean((1,2))*1425]))
                panel = np.stack(rows)
                m3 = panel[:,:,0].mean()
                panel[:,:,0] /= volume/100
                np.testing.assert_allclose(levels.loc[policy,world,arm], [m3,*panel.mean((0,1))],atol=1e-8)
                blocks.append(panel)
            change = blocks[0]-blocks[1]
            dr, sr = np.random.default_rng(1121), np.random.default_rng(198)
            estimates = []
            for _ in range(399):
                starts = dr.integers(span,size=(span+3)//4)
                sampled = [(i+t)%span for i in starts for t in range(4)][:span]
                ds = np.repeat(np.arange(len(days)),np.bincount(sampled,minlength=span)[offsets])
                seeds = sr.integers(5,size=5)
                estimates.append(change[seeds][:,ds].mean((0,1)))
            lo, hi = np.quantile(estimates,[.025,.975],axis=0)
            mu = change.mean((0,1))
            row = deltas.loc[world,arm]
            np.testing.assert_allclose(row.iloc[:-1].astype(float), [*mu,*lo,*hi], atol=1e-8)
            assert row.passed==bool(mu[0]<=-1 and hi[0]<0 and max(hi[1:])<=0)
    assert len(levels)==8 and len(deltas)==4
    print("Checked 40 trajectory archives, 33 dates, raw meter volumes, eight levels, four paired contrasts and gates.")

if __name__=="__main__":
    main()
