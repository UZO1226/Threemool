"""Measure shield-correction overlap on aligned live, proposal-fixed, and neutral runs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EPS = 1e-6


def cell_counts(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage / world
    folder = root / "e333_command_balance" / cell
    with np.load(folder/"original.npz") as src, np.load(folder/"neutral.npz") as base, \
            np.load(root/"e346_fixed_actor"/cell/"both.npz") as f:
        day, member, code = (src[k] for k in ("day","member","code"))
        np.testing.assert_array_equal(code, f["code"])
        for data in (base, f):
            np.testing.assert_array_equal(day, data["day"])
            np.testing.assert_array_equal(member, data["member"])
        live_actor, live_request, live_air = src["commands"].transpose(2,0,1)
        base_actor, base_request, base_air = base["commands"].transpose(2,0,1)
        fixed_air = f["trace"][...,0]
    age = np.arange(120) - (6*((code-1)//3) + 12)[:,None]
    post = (code[:,None]>0) & (age>=0)
    np.testing.assert_array_equal(live_request[post], live_actor[post])
    np.testing.assert_array_equal(base_request, base_actor)
    neutral = base_air-base_request
    live = live_air-live_request
    fixed = fixed_air-base_request
    new_live = (live>EPS) & (neutral<=EPS) & post
    new_fixed = (fixed>EPS) & (neutral<=EPS) & post
    # A genuine onset must follow a post-window step without an upward correction.
    onset = np.zeros_like(post)
    onset[:,1:] = new_live[:,1:] & post[:,:-1] & (live[:,:-1]<=EPS)
    categories = 2*new_live.astype(int) + new_fixed
    core=dict(seed=seed,stage=stage,world=world)
    rows, totals = [], []
    for period, mask in (("post",post),("first_90",post & (age<6))):
        def volume(values, selected):
            return np.where(selected,values,0).sum()*.25/len(day)
        counts=[]
        for k,name in enumerate(("neither","fixed_only","live_only","both")):
            selected = mask & (categories==k)
            counts.append(int(selected.sum()))
            rows.append(dict(**core,period=period,category=name,steps=counts[-1],
                             dates=int(len(np.unique(day[selected.any(axis=1)]))),
                             episodes=int(selected.any(axis=1).sum()),
                             live_extra_m3=volume(live-neutral,selected),
                             fixed_extra_m3=volume(fixed-neutral,selected)))
        assert sum(counts)==mask.sum()
        actors=volume(live_actor-base_actor,mask)
        corr=volume(live-neutral,mask)
        actual=volume(live_air-base_air,mask)
        np.testing.assert_allclose(actors+corr,actual,atol=1e-8,rtol=0)
        begins=onset & mask
        totals.append(dict(**core,period=period,steps=int(mask.sum()),live_new=int((new_live & mask).sum()),
                           fixed_new=int((new_fixed & mask).sum()),shared=counts[3],
                           live_new_extra_m3=volume(live-neutral,new_live & mask),
                           live_onsets=int(begins.sum()),onset_episodes=int(begins.any(axis=1).sum()),
                           onset_dates=int(len(np.unique(day[begins.any(axis=1)]))),
                           actor_m3=actors,shield_m3=corr,live_air_m3=actual,
                           fixed_air_m3=volume(fixed_air-base_air,mask)))
    return rows,totals


def run(root):
    overlaps,totals=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                r,t=cell_counts(root,seed,stage,world)
                overlaps.extend(r)
                totals.extend(t)
    df=pd.DataFrame(totals)
    keys=["seed","stage","world"]
    post=df.query("period=='post'").set_index(keys).sort_index()
    raw=pd.read_csv(HERE.parent/"e333/phases.csv")
    ref=raw.query("arm=='original' and phase in ['after','overnight']").groupby(keys).sum(numeric_only=True)
    assert post.index.equals(ref.index)
    for left,right in (("actor_m3","actor"),("shield_m3","shield"),("live_air_m3","delivered")):
        np.testing.assert_allclose(post[left],ref[right],rtol=0,atol=1e-8)
    archive=pd.read_csv(HERE.parent/"e346/correction_air.csv").query("arm=='both'").groupby(keys).air_m3.sum()
    np.testing.assert_array_equal(archive.index,post.index)
    np.testing.assert_allclose(archive,post.fixed_air_m3,atol=1e-8,rtol=0)
    df.to_csv(HERE/"conditions.csv",index=False)
    pd.DataFrame(overlaps).to_csv(HERE/"overlap.csv",index=False)
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    six.merge(df.query("stage=='fit'"),on=["seed","world"],validate="one_to_many").to_csv(HERE/"six_conditions.csv",index=False)
    print(df.groupby("period")[["steps","live_new","fixed_new","shared","live_onsets","onset_episodes"]].sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
