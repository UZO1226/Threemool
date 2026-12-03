"""Fit paired outcome contrasts from the last decision to the first."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e667"))
from episode_history import build, cluster, ENDS, FIELDS, policy, metrics, reached, CUTOFF
from first_tables import solve
from all_prefixes import sources

WATER = [(0, 0, 0), (1, 1, 1), (4, 1, 1), (1, 4, 1), (4, 4, 4)]


def observations(root, bank):
    result = np.empty((len(bank.frame), 6, 15))
    inputs = reached.logs()
    for key, rows in bank.frame.groupby(policy.KEY).indices.items():
        days, member, code, _, _, paths, _ = sources(root, key, inputs)
        np.testing.assert_array_equal(bank.frame.day.to_numpy()[rows], days)
        np.testing.assert_array_equal(bank.frame.member.to_numpy()[rows], member)
        t = np.where(code, 15 + 6*((code-1)//3), 2)
        i = np.arange(len(rows))
        for branch, path in enumerate(paths):
            first = cluster.sensors(path[i, t-2], path[i, t-1])
            second = cluster.sensors(path[i, t-1], path[i, t])
            last = cluster.sensors(path[i, t], path[i, t+1])
            np.testing.assert_array_equal(first, bank.obs[rows])
            np.testing.assert_array_equal(second, bank.later[rows, branch//2])
            np.testing.assert_array_equal((2*(path[i,t+1,1]>3.2)+(path[i,t+1,2]>2)), bank.final[rows,branch])
            result[rows, branch] = np.column_stack((first, second, last))
    return result


def fit_contrast(x, target, weights):
    """One unit of total weight per unique date; do not penalize the intercept."""
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x-center)**2, axis=0, weights=weights))
    scale[scale < 1e-8] = 1
    z = (x-center)/scale
    intercept = np.average(target, axis=0, weights=weights)
    gram = z.T @ (weights[:,None]*z) + np.eye(z.shape[1])
    coef = np.linalg.solve(gram, z.T @ (weights[:,None]*(target-intercept)))
    return center, scale, intercept, coef


def select(x, targets, train, weight):
    contrasts = targets[:,1:] - targets[:,:1]
    mu, scale, offset, beta = fit_contrast(x[train], contrasts[train], weight)
    pred = (x-mu)/scale @ beta + offset
    return np.column_stack((np.zeros(len(x)),pred)).argmin(axis=1)


def train_policy(feats, costs, train, weights, mode):
    size = len(feats)
    i = np.arange(size)
    terminal = np.empty((size,6),int)
    for branch in range(6):
        width = 10 if mode=="early75" else 15
        terminal[:,branch] = 2*branch + select(feats[:,branch,:width],
                                                costs[:,2*branch:2*branch+2],train,weights)
    next_arm = np.empty((size,3),int)
    for p in range(3):
        completions = terminal[:,2*p:2*p+2]
        scored = np.broadcast_to([4*p,4*p+2],completions.shape) if mode=="release_target" else completions
        second = select(feats[:,2*p,:10],costs[i[:,None],scored],train,weights)
        next_arm[:,p] = completions[i,second]
    return next_arm


def score(bank, train, arms):
    worst = 0.
    air = -np.inf
    for group in bank.frame.iloc[train].groupby(policy.KEY).indices.values():
        r = train[group]
        d = bank.delta[r, arms[r]].mean(axis=0)
        d[:,0] *= 100/bank.base[r,:,0].mean(axis=0)
        normalized = (d-policy.LIMIT)/policy.SCALE
        worst = max(worst, normalized.max())
        air = max(air,normalized[:,0].max())
    return round(worst,10),round(air,10)


def weekly(bank, features, past):
    train = past[bank.frame.active.to_numpy()[past]]
    days = bank.frame.day.iloc[train]
    size = len(features)
    modes = ("joint","early75","release_target")
    if days.nunique()<2:
        return dict.fromkeys(modes,np.zeros(size,int)), -1, []
    weights = 1/days.map(days.value_counts()).to_numpy()
    reference = np.average(bank.base[train,:,0], axis=0, weights=weights)
    # Only the matured rows supply outcomes. Other rows hold dummy training targets.
    scaled = np.zeros_like(bank.delta)
    scaled[train] = bank.delta[train]/policy.SCALE
    scaled[train,:,:,0] *= 100/reference
    rr = np.arange(size)
    best = None
    records = []
    for k, water in enumerate(WATER):
        costs = (scaled @ np.array((1,*water))).mean(axis=2)
        tail = train_policy(features,costs,train,weights,"joint")
        parent = select(features[:,0,:5],costs[rr[:,None],tail],train,weights)
        arms = tail[rr,parent]
        ranking = (*score(bank,past,arms),k)
        records.append(dict(candidate=k,violation=ranking[0],air=ranking[1]))
        if best is None or ranking<best:
            best, saved_cost, first, chosen = ranking, costs, parent, arms
    output = {"joint": chosen}
    for mode in modes[1:]:
        tail = train_policy(features,saved_cost,train,weights,mode)
        output[mode] = tail[rr,first]
        np.testing.assert_array_equal(output[mode]//4,chosen//4)
    return output,best[-1],records


def capacity(bank, log):
    cert, witness = [], []
    for (seed,stage), g in log.query("mode=='joint'").groupby(["seed","stage"]):
        blocks, candidates, values = {},{},{}
        grid = np.arange(4)
        ids = []
        for world,part in g.groupby("world"):
            r = part.row.to_numpy()
            ids.append(part[policy.ID].to_numpy())
            a = 4*(part.arm.to_numpy()[:,None]//4)+grid
            effect = bank.delta[r[:,None],a].copy()/len(r)
            effect[...,0] *= 100/bank.base[r,:,0].mean(axis=0)
            blocks[world] = effect.reshape(len(r),4,8)
            candidates[world],values[world] = a,r
        np.testing.assert_array_equal(*ids)
        for scope in ("raw","refit","paired"):
            worlds = ("raw","refit") if scope=="paired" else (scope,)
            picked = solve(np.concatenate([blocks[w] for w in worlds],axis=-1))
            cert.append(dict(seed=seed,stage=stage,scope=scope,possible=picked is not None))
            if picked is None:
                continue
            for w in worlds:
                r = values[w]
                arms = candidates[w][np.arange(len(r)),picked]
                effect = bank.delta[r,arms].mean(axis=0)
                effect[:,0] *= 100/bank.base[r,:,0].mean(axis=0)
                assert (effect<=policy.LIMIT+1e-8).all()
                witness.append(bank.frame.iloc[r][policy.KEY+policy.ID].assign(scope=scope,arm=arms))
    return pd.DataFrame(cert),pd.concat(witness,ignore_index=True) if witness else pd.DataFrame()


def run(root, pilot):
    bank = build(root)
    features = observations(root,bank)
    dates = pd.to_datetime(bank.frame.day)
    cuts = dates.where(bank.frame.stage.eq("fit"),dates[bank.frame.stage.eq("check")].min()).dt.to_period("W-SUN").dt.start_time
    rows, candidates = [], []
    for cut,idx in bank.frame.groupby(cuts).indices.items():
        if pilot and str(cut.date())!=CUTOFF:
            continue
        if pilot:
            idx = idx[bank.frame.seed.to_numpy()[idx]==11]
        past = np.flatnonzero(bank.frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<cut))
        policies, winner, tested = weekly(bank,features,past)
        for row in tested:
            candidates.append(row|dict(cutoff=cut.date(),chosen=row["candidate"]==winner))
        for mode, arms in policies.items():
            rows.append(bank.frame.iloc[idx][policy.KEY+policy.ID+["active"]].assign(
                row=idx,cutoff=cut.date(),train_days=dates.iloc[past].nunique(),mode=mode,
                candidate=winner,branch=arms[idx]//2,arm=arms[idx]))
    log = pd.concat(rows)
    table = metrics(bank,log)
    seeds = table.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
    if not pilot:
        seeds["both"] = seeds.fit & seeds.check
    bounds,witness = capacity(bank,log)
    print(seeds.groupby(["mode","control"]).sum().to_string(), flush=True)
    print(bounds.groupby(["stage","scope"]).possible.sum().to_string(), flush=True)
    if not pilot:
        for filename,obj in (("decisions",log.drop(columns="row")),("metrics",table),("by_seed",seeds.reset_index()),
                             ("training",pd.DataFrame(candidates)),("bounds",bounds),("witness",witness)):
            obj.to_csv(HERE/f"{filename}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(args.root,args.pilot)
