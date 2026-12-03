"""Fit three guarded aeration decisions jointly on completed operating weeks."""
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e623.verify import costs
from e628 import menus

KEY = menus.first.KEY
ID = menus.first.ID
ENDS = (95, 120)
FIELDS = ("volume", "change_nh", "change_do")
LIMIT = np.array([-.5, 0, 0, .05])
SCALE = np.array([.5, 15, 15, .05])


@dataclass
class Bank:
    frame: pd.DataFrame
    nodes: list
    features: list
    available: list
    distinct: list
    delta: np.ndarray
    base: np.ndarray


def load(root):
    offers = pd.read_csv(menus.HERE/"offers.csv")
    frames, nodes, features, available, distinct, deltas, bases = [], [], [], [], [], [], []
    for (seed, stage, world), g in offers.groupby(KEY):
        with np.load(root/menus.first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            traces = f["original"].swapaxes(0,1)
            off = f["neutral"]
            ix = pd.MultiIndex.from_arrays([f["day"], f["member"]], names=ID)
            g = g.set_index(ID).loc[ix].reset_index()
        start = g.start.to_numpy()
        rr = np.arange(len(g))
        four = g[["low_keep","low_change","high_keep","high_change"]].to_numpy()
        two = four[:, [0,2]]
        flows = np.stack([traces[rr[:,None], np.arange(5), start[:,None]+j, 0] for j in range(3)], axis=-1)
        leaves = []
        for keep in four.T:
            same = (flows[:,:,:2] == flows[rr,keep,None,:2]).all(axis=-1)
            flip = same & (flows[:,:,2] != flows[rr,keep,None,2])
            leaves.extend((keep, np.where(flip.any(axis=1),flip.argmax(axis=1),keep)))
        eight = np.stack(leaves, axis=1)
        levels = [two[:,:1], two, four, eight]
        for a in range(5):
            # Equal command sequences must lead to identical full endpoint trajectories.
            eq = (flows[rr[:,None],eight] == flows[:,a,None]).all(axis=-1)
            assert eq.any(axis=1).all()
            np.testing.assert_array_equal(traces[rr,eight[rr,eq.argmax(axis=1)]], traces[:,a])
        x, live, unique = [], [], []
        for j, plans in enumerate(levels[:3]):
            end = np.maximum(start+j-1, 1)
            prev = traces[rr[:,None],plans,end[:,None]]
            before = traces[rr[:,None],plans,end[:,None]-1]
            change = prev[...,1:].astype(np.float32).astype(float)-before[...,1:].astype(np.float32).astype(float)
            x.append(np.concatenate((.25*prev[...,:1],change),axis=2))
            children = flows[rr[:,None],levels[j+1],j]
            live.append((children[:,::2]!=children[:,1::2]) & g.active.to_numpy()[:,None])
            uniq = np.ones(plans.shape,bool)
            for p in range(1,plans.shape[1]):
                history = flows[rr[:,None],plans[:,:p],:j]
                uniq[:,p] = ~(history==flows[rr,plans[:,p],None,:j]).all(axis=-1).any(axis=1)
            unique.append(uniq)
        base = np.stack([costs(off,e) for e in ENDS],axis=1)
        delta = np.stack([np.stack([costs(tr,e) for e in ENDS],axis=1)-base for tr in traces.swapaxes(0,1)],axis=1)
        nodes.append(levels)
        features.append(x)
        available.append(live)
        distinct.append(unique)
        frames.append(g)
        deltas.append(delta)
        bases.append(base)
    def combine(parts):
        return [np.concatenate(level) for level in zip(*parts)]
    return Bank(pd.concat(frames,ignore_index=True),combine(nodes),combine(features),combine(available),
                combine(distinct),np.concatenate(deltas),np.concatenate(bases))


@dataclass(frozen=True)
class Rule:
    field: int = -1
    value: float = 0
    above: bool = False

    def evaluate(self, features):
        if self.field < 0:
            return np.full(features.shape[:-1], self.above)
        return (features[...,self.field] > self.value) == self.above


KEEP = Rule()


def candidates(bank, rows, stage):
    measures = bank.features[stage][rows][bank.available[stage][rows] & bank.distinct[stage][rows]]
    rules = [KEEP, Rule(above=True)]
    if len(measures):
        for field, value in enumerate(np.median(measures,axis=0)):
            rules.extend(Rule(field,value,above) for above in (False,True))
    return rules


def choices(bank, rows, stage, rule, early=False):
    observations = bank.features[stage][rows]
    if early:
        observations = np.repeat(bank.features[1][rows], 2, axis=1)
    return bank.available[stage][rows] & rule.evaluate(observations)


def advance(actions, prefix):
    return 2*prefix + actions[np.arange(len(prefix)),prefix]


def train(bank, cutoff):
    dates = bank.frame.day.to_numpy(dtype="datetime64[D]")
    rows = np.flatnonzero((bank.frame.stage=="fit") & (dates+1<cutoff))
    days = np.unique(dates[rows])
    if len(days)<2:
        return (KEEP,KEEP,KEEP), KEEP, days
    # Rows from a simulated plant and seed are contiguous within each completed-week subset.
    groups = bank.frame.iloc[rows].groupby(KEY,sort=False).indices
    starts = np.array([idx[0] for idx in groups.values()])
    lengths = np.array([len(idx) for idx in groups.values()])
    np.testing.assert_array_equal(starts, np.r_[0,np.cumsum(lengths)[:-1]])
    base = np.add.reduceat(bank.base[rows], starts, axis=0)/lengths[:,None,None]
    local = np.arange(len(rows))
    def score(prefix, tail, rules):
        leaf = advance(tail,prefix)
        rank = bank.nodes[3][rows,leaf]
        total = np.add.reduceat(bank.delta[rows,rank],starts,axis=0)/lengths[:,None,None]
        total[...,0] *= 100/base[...,0]
        norm = (total-LIMIT)/SCALE
        switches = (leaf//4 + (leaf//2)%2 + leaf%2).sum()
        return (round(max(0.,norm.max()),10),round(norm[...,0].max(),10),switches,
                sum(r.field>=0 for r in rules))
    options = [candidates(bank,rows,j) for j in range(3)]
    actions = [[choices(bank,rows,j,r) for r in seq] for j,seq in enumerate(options)]
    best, winning = None, None
    for a,b in product(range(len(options[0])),range(len(options[1]))):
        prefix = advance(actions[1][b],actions[0][a][:,0].astype(int))
        for c,tail in enumerate(actions[2]):
            rules = (options[0][a],options[1][b],options[2][c])
            val = score(prefix,tail,rules)
            if best is None or val<best:
                best, winning = val,rules
    r0,r1,_ = winning
    prefix = advance(choices(bank,rows,1,r1),choices(bank,rows,0,r0)[local,0].astype(int))
    precommit = min(options[1], key=lambda r:score(prefix,choices(bank,rows,2,r,early=True),(r0,r1,r)))
    return winning, precommit, days


def run(root, pilot):
    bank = load(root)
    frame = bank.frame
    cutoffs = pd.to_datetime(frame.day.where(frame.stage=="fit", frame.loc[frame.stage=="check","day"].min()))
    cutoffs -= pd.to_timedelta(cutoffs.dt.weekday,unit="D")
    logs, rule_log = [], []
    for date, subset in frame.groupby(cutoffs).indices.items():
        rules, early, days = train(bank,np.datetime64(date.date()))
        rows = subset[frame.seed.to_numpy()[subset]==11] if pilot else subset
        if not len(rows):
            continue
        for j,rule in enumerate((*rules,early)):
            rule_log.append(dict(cutoff=str(date.date()),stage=("45","60","75","early75")[j],
                                 field="constant" if rule.field<0 else FIELDS[rule.field],
                                 threshold=rule.value,above=rule.above,training_days="|".join(map(str,days))))
        first = choices(bank,rows,0,rules[0])[:,0].astype(int)
        prefix = advance(choices(bank,rows,1,rules[1]),first)
        choices75 = {}
        for name, rule, pre in (("joint",rules[2],False),("early",early,True),("keep",KEEP,False)):
            leaf = advance(choices(bank,rows,2,rule,early=pre),prefix)
            choices75[name] = bank.nodes[3][rows,leaf]
        record = frame.iloc[rows][KEY+ID].copy()
        record["row"] = rows
        record["cutoff"] = str(date.date())
        record["prefix"] = prefix
        record["eligible"] = bank.available[2][rows,prefix]
        record["alternative"] = bank.nodes[3][rows,2*prefix+1]
        logs.append(record.assign(**choices75))
    merged = pd.concat(logs,ignore_index=True).sort_values("row")
    metrics = []
    for key,g in merged.groupby(KEY):
        rows = g.row.to_numpy()
        changed = (g.joint!=g.keep).astype(float).where(g.eligible)
        rate = changed.groupby([g.day,g.prefix]).transform("mean").fillna(0).to_numpy(float)
        for name in ("joint","early","keep","matched"):
            if name=="matched":
                weight = rate[:,None,None]
                out = (1-weight)*bank.delta[rows,g.keep]+weight*bank.delta[rows,g.alternative]
            else:
                out = bank.delta[rows,g[name]]
            for j,end in enumerate(ENDS):
                delta = out[:,j].mean(axis=0)
                saving = -100*delta[0]/bank.base[rows,j,0].mean()
                water = (delta[1:]<=LIMIT[1:]+1e-9).all()
                metrics.append(dict(zip(KEY,key))|dict(method=name,end=end,saving=saving,half=water and saving>=.5-1e-9)|
                               dict(zip(menus.first.FIELDS,delta)))
    result = pd.DataFrame(metrics)
    print(result.groupby(["method","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        merged.drop(columns="row").to_csv(HERE/"decisions.csv",index=False)
        pd.DataFrame(rule_log).to_csv(HERE/"rules.csv",index=False)
        result.to_csv(HERE/"metrics.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
