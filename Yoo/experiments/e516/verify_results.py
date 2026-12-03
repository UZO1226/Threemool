"""Reintegrate source outcomes and check when the compared policies could first differ."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e500"))
from verify import verify, integrate

METHODS = ("water","fixed","flex","late","both")
PROJECT = "e516_feasible_continuations"



def outcomes(paths, neutral, r, first, parent):
    truth = []
    for h in (0,1):
        options = [m for m in range(16) if m%4 == first + 2*h and m.bit_count()<=3
                   and (m^parent).bit_count()<=2]
        ok = np.ones(len(options),bool)
        for end in (95,120):
            baseline = integrate(neutral[r:r+1],end)
            for j,m in enumerate(options):
                delta = integrate(paths[m,r:r+1],end)-baseline
                ok[j] &= -100*delta[0]/baseline[0] >= .5-1e-9 and (
                    delta[1:]<=np.array([0,0,.05])+1e-9).all()
        truth.append((len(options),ok.any()))
    return truth


def prefix_counts(root, seed):
    # e513 and e516 use the same 45-minute state, parent, mask budget and eligibility.
    src = root/"e513_two_stage_delivery"/f"s{seed}"
    decisions = pd.read_csv(src/"decisions.csv").query("method=='water' and neighbors>0")
    result = []
    for (stage,world), group in decisions.groupby(["stage","world"]):
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            rows = {key:r for r,key in enumerate(zip(f["day"],f["member"]))}
            paths = f["paths"]
        with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as f:
            neutral = np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
        counts = np.zeros(3,int)
        for d in group.itertuples():
            truth = outcomes(paths,neutral,rows[d.day,d.member],d.original%2,d.parent)
            counts[sum(int(exists) for _,exists in truth)] += 1
        result.append(dict(seed=seed,stage=stage,world=world,neither=counts[0],one=counts[1],both=counts[2]))
    return result


def audit_seed(root, seed):
    folder = f"s{seed}"
    src = root/PROJECT/folder
    log = pd.read_csv(src/"decisions.csv")
    forecast = pd.read_csv(src/"forecasts.csv")
    for (stage,world), group in log.groupby(["stage","world"]):
        name = f"{stage}_{world}"
        with np.load(root/"e416_four_flow_choices"/folder/f"{name}.npz") as f:
            day,member,code,paths = (f[k] for k in ("day","member","code","paths"))
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            neutral = np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
        with np.load(root/"e513_two_stage_delivery"/folder/f"{name}_water.npz") as ref, np.load(src/f"{name}_water.npz") as base:
            for key in ("day","member","mask","trace"):
                np.testing.assert_array_equal(ref[key],base[key])
        active = np.flatnonzero(code)
        timed = {}
        index = list(zip(day[active],member[active]))
        for method in METHODS:
            d = group[group.method==method].set_index(["day","member"]).loc[index]
            at45,chosen = d.at45.to_numpy(),d.chosen.to_numpy()
            assert all(int(a^b).bit_count()<=2 for a,b in zip(chosen,d.parent))
            assert all(int(a).bit_count()<=3 for a in chosen)
            np.testing.assert_array_equal(at45%4,chosen%4)
            for r,a,c,t in zip(active,at45,chosen,d.step60):
                np.testing.assert_array_equal(paths[a,r,:t],paths[c,r,:t])
            timed[method] = at45
        for first,other in (("water","late"),("flex","both")):
            np.testing.assert_array_equal(timed[first],timed[other])
        pred = forecast.query("stage==@stage and world==@world").set_index(["day","member","h"])
        flex = group[group.method=="flex"].set_index(["day","member"]).loc[index]
        assert len(pred)==2*(flex.neighbors>0).sum() and pred.index.is_unique
        assert pred[["near","past"]].ge(0).all().all() and pred[["near","past"]].le(1).all().all()
        for r,(_, decision) in zip(active,flex.iterrows()):
            if not decision.neighbors:
                continue
            truth = outcomes(paths,neutral,r,decision.original%2,int(decision.parent))
            for h,(count,exists) in enumerate(truth):
                record = pred.loc[day[r],member[r],h]
                assert count == record.options and decision.parent == record.parent
                assert bool(record.event) == exists
    print(seed, "both branches, matched 45-minute decisions and prior policy verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--prefix-only", action="store_true")
    a=p.parse_args()
    if a.prefix_only:
        if a.seed is None:
            p.error("--prefix-only requires --seed")
        print(pd.DataFrame(prefix_counts(a.root,a.seed)).to_csv(index=False),end="")
        raise SystemExit
    if a.seed is None:
        verify(a.root,HERE,PROJECT,METHODS,tuple(("water",m) for m in METHODS[1:]))
    for s in ([a.seed] if a.seed is not None else range(10,15)):
        audit_seed(a.root,s)
