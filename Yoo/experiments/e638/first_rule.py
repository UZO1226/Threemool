"""Fit one first-flow decision per checkpoint or one shared first-flow decision."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e632 import direction
from e625 import first

joint = direction.joint
FIELDS = first.FIELDS


def parse_rule(row):
    field = -1 if row.field == "constant" else joint.FIELDS.index(row.field)
    return joint.Rule(field, row.threshold, row.above)


def prepare(root):
    bank = joint.load(root)
    frame = bank.frame
    reverse, _ = direction.orientations(bank, root)
    saved = pd.read_csv(direction.HERE/"rules.csv", float_precision="round_trip").query("mode=='both'")
    original = pd.read_csv(direction.HERE/"decisions.csv").query("mode=='both'").set_index(joint.KEY+joint.ID)
    original = original.loc[pd.MultiIndex.from_frame(frame[joint.KEY+joint.ID])]
    cutoff = pd.to_datetime(frame.day.where(frame.stage=="fit", frame.loc[frame.stage=="check","day"].min()))
    cutoff = (cutoff-pd.to_timedelta(cutoff.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    np.testing.assert_array_equal(cutoff, original.cutoff)
    arms = np.zeros((len(frame), 2), int)
    for date, idx in frame.groupby(cutoff).indices.items():
        part = saved[saved.cutoff==date].sort_values("slot")
        rules = [parse_rule(r) for r in part.itertuples()]
        ordered = np.flatnonzero(part.ordered.to_numpy())
        for high in (False, True):
            options = [[joint.Rule(above=high)], [rules[1]], [rules[2]]]
            _, _, arms[idx,int(high)] = next(direction.routes(bank,idx,options,reverse,ordered))
        historical = original.leaf.to_numpy()[idx]//4
        np.testing.assert_array_equal(arms[idx,historical], original["rank"].to_numpy()[idx])
    return bank, cutoff, arms, original.leaf.to_numpy()//4


def fit(bank, arms, rows, options):
    groups = bank.frame.iloc[rows].groupby(joint.KEY).indices.values()
    best = None
    for rule in options:
        high = joint.choices(bank, rows, 0, rule)[:,0]
        selected = arms[rows,high.astype(int)]
        delta = bank.delta[rows,selected]
        loss = []
        for indices in groups:
            physical = delta[indices].mean(axis=0)
            physical[:,0] *= 100/bank.base[rows[indices],:,0].mean(axis=0)
            loss.append((physical-joint.LIMIT)/joint.SCALE)
        loss = np.stack(loss)
        score = (round(max(0., loss.max()),10), round(loss[...,0].max(),10),
                 high.sum(), int(rule.field >= 0))
        if best is None or score < best:
            best, winner = score, rule
    return winner


def choose(bank, cutoff, arms, pilot):
    frame = bank.frame
    dates = frame.day.to_numpy(dtype="datetime64[D]")
    seeds = frame.seed.to_numpy()
    selected = {method:np.zeros(len(frame),bool) for method in ("local","pooled")}
    log = []
    for date, group in frame.groupby(cutoff).indices.items():
        past = np.flatnonzero((frame.stage=="fit") & (dates+1 < np.datetime64(date)))
        ndays = len(np.unique(dates[past]))
        options = joint.candidates(bank,past,0) if ndays >= 2 else [joint.KEEP]
        for scope in ("pooled", *( [11] if pilot else range(10,15))):
            train = past if scope=="pooled" else past[seeds[past]==scope]
            rows = group if scope=="pooled" else group[seeds[group]==scope]
            rule = fit(bank,arms,train,options) if len(options)>1 else options[0]
            method = "pooled" if scope=="pooled" else "local"
            selected[method][rows] = joint.choices(bank,rows,0,rule)[:,0]
            log.append(dict(cutoff=date,scope=scope,method=method,days=ndays,rows=len(train),
                            forks=int(bank.available[0][train].sum()),field="constant" if rule.field<0 else joint.FIELDS[rule.field],
                            threshold=rule.value,above=rule.above))
    return selected, log


def bound(terms, flows, selected, costs, traces, key):
    rr = np.arange(len(selected))
    allowed = flows == flows[rr,selected,None]
    ranks = np.where(allowed,np.arange(flows.shape[1]),selected[:,None])
    changed = (traces.swapaxes(0,1) != traces[selected,rr][:,None]).any(axis=(2,3))
    selection, minimum = first.prefix.omissions.solve(terms[rr[:,None],ranks], changed[rr[:,None],ranks])
    order = np.argsort(np.arange(flows.shape[1])[None,:]!=selected[:,None],axis=1,kind="stable")
    other = first.verify.replacements(costs[rr[:,None],order].reshape(len(rr),flows.shape[1],8),
                                     allowed[rr[:,None],order],changed[rr[:,None],order])
    assert minimum == other, key
    if selection is not None:
        pick = ranks[rr,selection]
        assert allowed[rr,pick].all()
        assert (costs[rr,pick].sum(axis=0) <= joint.LIMIT+1e-8).all()
    return minimum


def run(root, pilot):
    bank, cutoff, arms, old = prepare(root)
    selected, rules = choose(bank, cutoff, arms, pilot)
    selected.update(original=old,low=np.zeros_like(old),high=bank.available[0][:,0])
    previous = pd.read_csv(direction.HERE/"metrics.csv").query("mode=='both'").set_index(joint.KEY+["end"])
    old_bound = pd.read_csv(HERE.parent/"e636/bounds.csv").query("locked==1").set_index(joint.KEY)
    records, metrics, bounds = [], [], []
    for key, rows in bank.frame.groupby(joint.KEY).indices.items():
        seed, stage, world = key
        if pilot and seed!=11:
            continue
        frame = bank.frame.iloc[rows]
        live = bank.available[0][rows,0]
        record = frame[joint.KEY+joint.ID].copy().assign(cutoff=cutoff.iloc[rows], live=live,
                         low_rank=arms[rows,0],high_rank=arms[rows,1])
        with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            tr, off = f["original"], f["neutral"]
            np.testing.assert_array_equal(f["day"],frame.day)
            np.testing.assert_array_equal(f["member"],frame.member)
        rr = np.arange(len(rows))
        flows = tr[:,rr,frame.start.to_numpy(),0].T
        np.testing.assert_array_equal(np.ptp(flows,axis=1)>0,live)
        np.testing.assert_array_equal(flows[rr,arms[rows,0]], flows.min(axis=1))
        np.testing.assert_array_equal(flows[rr,arms[rows,1]], flows.max(axis=1))
        terms = first.prefix.step.capacity.contributions(tr,off)
        costs = bank.delta[rows].copy()/len(rows)
        costs[...,0] *= 100/bank.base[rows,:,0].mean(axis=0)
        np.testing.assert_allclose(costs,terms,atol=1e-8,rtol=0)
        probabilities = {name: flags[rows].astype(float) for name,flags in selected.items()}
        local = pd.Series(probabilities["local"],index=frame.index)
        probabilities["matched"] = local.where(live).groupby(frame.day).transform("mean").where(live,0).to_numpy()
        for method,p in probabilities.items():
            record[method] = p
            lo, hi = (bank.delta[rows,arms[rows,i]] for i in (0,1))
            average = (lo+p[:,None,None]*(hi-lo)).mean(axis=0)
            for j,end in enumerate(joint.ENDS):
                delta = average[j]
                saving = -100*delta[0]/bank.base[rows,j,0].mean()
                half = saving>=.5-1e-9 and (delta[1:]<=joint.LIMIT[1:]+1e-9).all()
                metrics.append(dict(zip(joint.KEY,key))|dict(method=method,end=end,saving=saving,half=half)
                               |dict(zip(FIELDS,delta)))
                if method=="original":
                    np.testing.assert_allclose(np.r_[delta,saving],previous.loc[(*key,end),FIELDS+["saving"]].to_numpy(float),
                                               atol=1e-8,rtol=0)
            if method in ("original","pooled","local"):
                rank = arms[rows,p.astype(int)]
                minimum = bound(terms,flows,rank,costs,tr,(*key,method))
                feasible = minimum is not None
                bounds.append(dict(zip(joint.KEY,key))|dict(method=method,feasible=feasible,min_tail_changes=minimum))
                if method=="original":
                    assert feasible == old_bound.loc[key,"feasible"]
        records.append(record)
    physical = pd.DataFrame(metrics)
    possible = pd.DataFrame(bounds)
    print(physical.groupby(["method","stage","end"]).half.sum().unstack(["stage","end"]))
    print(possible.groupby(["method","seed","stage"]).feasible.all().unstack("stage").groupby("method").sum())
    if not pilot:
        for name, data in (("metrics",physical),("bounds",possible),("decisions",pd.concat(records)),("rules",rules)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    run(a.root,a.pilot)
