"""Certify the opportunity to release a proposed flow plan to guarded FCSRL."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e443"))
from pairs import assignment, stable
sys.path.insert(0, str(HERE.parent/"e437"))
import sensitivity as replay

PROJECT = "e448_release_flow_plan"


@dataclass
class Costs:
    contributions: np.ndarray


def alternatives(root, study, seed, stage, world):
    tag = f"s{seed}"
    neutral, day, member, _ = replay.source(root, seed, stage, world, "neutral")
    with np.load(root/"e392_single_step_probe"/tag/stage/world/"cut.npz") as fallback, np.load(
            root/"e444_two_sensor_flow"/tag/f"{stage}_{world}_projection.npz") as original, np.load(
            root/"e416_four_flow_choices"/tag/f"{stage}_{world}.npz") as before:
        for source in (fallback, original, before):
            np.testing.assert_array_equal(source["day"], day)
            np.testing.assert_array_equal(source["member"], member)
        code = fallback["code"]
        np.testing.assert_array_equal(code, before["code"])
        released = fallback["paths"][0]
        planned = original["trace"]
        ids = np.searchsorted(stable.MASKS, original["mask"])
        cutoff = np.where(code>0, 14+6*((code-1)//3), 120)
        prefix = np.arange(120)<cutoff[:,None]
        np.testing.assert_array_equal(planned[prefix], released[prefix])
        np.testing.assert_array_equal(released[code==0], neutral[code==0])
    episodes = list(zip(day, member))
    center = replay.state_at_midnight(study, world, episodes, neutral)
    arm = replay.state_at_midnight(study, world, episodes, released)
    observed = np.stack([study.days[replay.overnight.successor(d)]["state"][0] for d in day])
    offset = observed-center.state
    zero = np.zeros_like(offset)
    nh = zero.copy()
    nh[:,0] = offset[:,0]
    np.testing.assert_array_equal(replay.morning(study, arm, zero)[0], released[:,96:])
    deltas, volume, extra = [], [], {}
    with np.load(root/"e438_robust_flow_allocation"/tag/f"{stage}_{world}.npz") as tails:
        np.testing.assert_array_equal(tails["masks"], stable.MASKS)
        for endpoint in stable.CONDITIONS:
            if endpoint in ("day", "carry"):
                n = 95 if endpoint == "day" else 120
                a, b, ref = planned[:,:n], released[:,:n], neutral[:,:n]
            else:
                suffix = replay.morning(study, arm, nh if endpoint=="nh4" else offset)[0]
                a = np.concatenate((planned[:,:96], tails[endpoint][ids, np.arange(len(day))]), axis=1)
                b = np.concatenate((released[:,:96], suffix), axis=1)
                ref = np.concatenate((neutral[:,:96], tails[f"neutral_{endpoint}"]), axis=1)
                extra[endpoint] = suffix
            np.testing.assert_array_equal(b[code==0], ref[code==0])
            base = stable.physical(ref)
            volume.append(base[:,0].mean())
            deltas.append(np.stack((stable.physical(a)-base, stable.physical(b)-base), axis=1))
    replay.overnight.publish(study.out/f"{stage}_{world}.npz", day=day, member=member, code=code, **extra)
    return day, member, np.stack(deltas, axis=2), np.array(volume)


def daily_choice(cells, date_index, robust):
    n = int(date_index.max())+1
    assert n == 12
    grouped = []
    for cell in cells:
        data = np.zeros((n,*cell.contributions.shape[1:]))
        np.add.at(data, date_index, cell.contributions)
        grouped.append(Costs(data))
    bits, _ = assignment(grouped, 0, 1, robust)
    full = np.concatenate([c.contributions if robust else c.contributions[:,:,:2] for c in grouped],axis=2)
    choices = (np.arange(1<<n)[:,None] >> np.arange(n)) & 1
    actual = full[np.arange(n), choices].sum(axis=1)
    feasible = actual.max(axis=(1,2)) <= 1e-9
    assert feasible.any() == (bits is not None)
    if bits is None:
        return None
    return bits[date_index]


@torch.no_grad()
def run(root, seed, smoke):
    study = replay.overnight.HistoricalStudy(seed, root/PROJECT)
    old = pd.read_csv(HERE.parent/"e444"/"metrics.csv").query("method=='projection' and seed==@seed").set_index(
        ["stage","world","correction","end"])
    flags, metrics, choices = [], [], []
    for stage in stable.STAGES:
        cells, physics = [], []
        for w in stable.WORLDS:
            day, member, delta, volume = alternatives(root, study, seed, stage, w)
            if physics:
                np.testing.assert_array_equal(day, previous_day)
                np.testing.assert_array_equal(member, previous_member)
            previous_day, previous_member = day, member
            cost = delta.copy()
            cost[...,0] *= 100/volume
            cells.append(Costs((cost-stable.LIMIT)/(len(day)*stable.UNIT)))
            physics.append((delta, volume))
            for j, end in enumerate(stable.CONDITIONS):
                actual = delta[:,0,j].mean(0)
                source = old.loc[stage,w,"carry" if end=="day" else end,95 if end=="day" else 120]
                np.testing.assert_allclose(actual, source[["air","nh","do","mean_nh4"]].to_numpy(float), atol=1e-8, rtol=0)
            if smoke:
                print(seed, stage, w, "verified shared prefix, release at midnight and original policy costs", flush=True)
                return
        _, date_index = np.unique(day, return_inverse=True)
        for label in ("carry", "all"):
            robust = label=="all"
            paired, _ = assignment(cells,0,1,robust)
            free = [paired,paired] if paired is not None else [assignment([c],0,1,robust)[0] for c in cells]
            date_bits = daily_choice(cells, date_index, robust)
            modes = {"plan":[np.zeros(len(day),int)]*2, "release":[np.ones(len(day),int)]*2,
                     "date":[date_bits]*2, "paired":[paired]*2, "free":free}
            passed = {}
            for mode, bits in modes.items():
                feasible = all(b is not None for b in bits)
                tag = dict(seed=seed, stage=stage, boundary=label, mode=mode)
                if feasible:
                    for w,(delta,volume),b in zip(stable.WORLDS,physics,bits):
                        d = delta[np.arange(len(b)), b].mean(axis=0)
                        savings = -100*d[:,0]/volume
                        ok = (savings>=.5-1e-8) & (d[:,1:]<=stable.LIMIT[1:]+1e-8).all(1)
                        feasible &= ok.all() if robust else ok[:2].all()
                        choices.append(dict(**tag,world=w,release=",".join(map(str,b))))
                        for j, end in enumerate(stable.CONDITIONS):
                            metrics.append(dict(**tag, world=w, endpoint=end, saving_pct=savings[j], half=ok[j],
                                                **dict(zip(replay.FIELDS,d[j]))))
                    if mode in ("date","paired","free"):
                        assert feasible
                flags.append(dict(**tag,feasible=feasible))
                passed[mode] = feasible
            assert max(passed["plan"],passed["release"])<=passed["date"]<=passed["paired"]<=passed["free"]
        print(seed, stage, "complete", flush=True)
    for name, table in (("bounds",flags),("metrics",metrics),("witness",choices)):
        pd.DataFrame(table).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        for name in ("bounds","metrics","witness"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.pivot(index=["seed","boundary","mode"],columns="stage",values="feasible").to_csv(HERE/"by_seed.csv")
