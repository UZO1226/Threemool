"""Value each local expert substitution against the historical default trajectory."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e674"))
from nearby import load,policy,score,features,proportions
sys.path.insert(0,str(HERE.parent/"e671"))
from recursive import capacity

MODES = ("day","full","local","default")


def choose(cost):
    norm = (cost-policy.LIMIT)/policy.SCALE
    worst = np.maximum(0,norm.max(axis=(0,2,3))).round(10)
    air = norm[...,0].max(axis=(0,2)).round(10)
    return np.lexsort((np.arange(len(air)),air,worst))[0]


def run(root,pilot):
    b,cuts,evaluation = load(root)
    key = policy.KEY+policy.ID
    prior = pd.read_csv(HERE.parent/"e674/decisions.csv").query("mode=='sensor'").set_index(key)
    default = pd.read_csv(HERE.parent/"e672/decisions.csv").query("mode=='pool'").set_index(key)
    training = pd.read_csv(HERE.parent/"e672/training.csv").query("mode=='pool' and chosen").set_index("cutoff")
    dates = pd.to_datetime(b.frame.day)
    rr = np.arange(len(b.frame))
    logs = []
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for cut,idx in b.frame.groupby(cuts).indices.items():
            if pilot and cut!="2021-07-26":
                continue
            if pilot:
                idx = idx[b.frame.seed.to_numpy()[idx]==11]
            past = rr[b.frame.stage.eq("fit")&(dates+pd.Timedelta(days=1)<pd.Timestamp(cut))]
            active = past[b.frame.active.to_numpy()[past]]
            ndays = dates.iloc[past].nunique()
            ready = dates.iloc[active].nunique()>=2
            baseline_id = 12+int(training.loc[cut,"step"]) if ready else 0
            if ready:
                ids = archive[cut+"_rows"]
                menu = np.zeros_like(evaluation)
                menu[ids] = np.concatenate([archive[cut+"_"+m+"_arms"] for m in ("group","pool")]).T
                np.testing.assert_array_equal(evaluation[idx],menu[idx])
                x = features(b.obs,proportions(menu),active)[:,:5]
                groups = [past[g] for _,g in sorted(b.frame.iloc[past].groupby(["seed","world"]).indices.items())]
                base = np.stack([b.base[g,:,0].mean(axis=0) for g in groups])
                ref = np.stack([b.delta[g,menu[g,baseline_id]].mean(axis=0) for g in groups])
                world_ids = np.array([int(b.frame.world.iat[g[0]]=="refit") for g in groups])
                per_world = []
                for world in ("raw","refit"):
                    all_world = past[b.frame.world.to_numpy()[past]==world]
                    rows = active[b.frame.world.to_numpy()[active]==world]
                    pools = {d:rows[g] for d,g in b.frame.iloc[rows].groupby("day").indices.items()}
                    per_world.append((pools,b.base[all_world,:,0].mean(axis=0)))
            for i in idx:
                ix = tuple(b.frame.iloc[i][key])
                original = prior.loc[ix]
                winners = dict.fromkeys(MODES,0)
                if ready and b.frame.active.iat[i]:
                    observations,neutral = [],[]
                    for w,(pools,denom) in enumerate(per_world):
                        donor_days = str(original["refit_dates" if w else "raw_dates"]).split("|")
                        costs = []
                        for d in donor_days:
                            r = pools[d]
                            dist = ((x[r]-x[i])**2).sum(axis=1)
                            r = r[np.isclose(dist,dist.min(),atol=1e-10,rtol=0)]
                            costs.append(b.delta[r[:,None],menu[r]].mean(axis=0))
                        observations.append(np.mean(costs,axis=0))
                        neutral.append(denom)
                    local = np.stack(observations)
                    diff = local-local[:,baseline_id:baseline_id+1]
                    np.testing.assert_array_equal(diff[:,baseline_id],0.)
                    for mode,fraction in (("day",1/ndays),("full",1)):
                        predicted = ref[:,None]+fraction*diff[world_ids]
                        np.testing.assert_array_equal(predicted[:,baseline_id],ref)
                        predicted[...,0] *= 100/base[:,None]
                        winners[mode] = choose(predicted)
                    local[...,0] *= 100/np.array(neutral)[:,None]
                    winners["local"] = choose(local)
                winners["default"] = baseline_id
                assert winners["local"]==original.expert
                assert evaluation[i,baseline_id]==default.loc[ix,"arm"]
                for mode,expert in winners.items():
                    logs.append(dict(row=i,cutoff=cut,mode=mode,days=ndays,expert=expert,arm=evaluation[i,expert]))
    log = pd.DataFrame(logs).join(b.frame[key+["active"]],on="row")
    table = score(b,log,evaluation)
    seeds = table.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
    if not pilot:
        seeds["both"] = seeds.fit & seeds.check
    print(seeds.groupby(["mode","control"]).sum().to_string(),flush=True)
    bounds,proofs = [],[]
    for mode,g in log.groupby("mode"):
        cert,witness = capacity(b,g.assign(mode="joint"))
        bounds.append(cert.assign(mode=mode))
        proofs.append(witness.assign(mode=mode))
    if not pilot:
        for name,obj in (("decisions",log.drop(columns="row")),("metrics",table),("by_seed",seeds.reset_index()),
                         ("bounds",pd.concat(bounds)),("witness",pd.concat(proofs))):
            obj.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(a.root,a.pilot)
