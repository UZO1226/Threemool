"""Select a three-decision sensor policy by its completed physical trajectories."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e683"))
from retrain import KEY,augment,native,neutral_days,prior,read,score,verify_endpoints

MODES = ("quality","prices","constant")
FIELDS = list(prior.nearby.FIELDS)
SCALE = prior.nearby.policy.SCALE
LIMIT = prior.nearby.policy.LIMIT


def node_options(actions,axes):
    return [(-1,a,a) for a in range(actions)] + [
        (axis,a,b) for axis in axes for a,b in product(range(actions),repeat=2) if a!=b]


START = node_options(3,(3,4))
LATER = node_options(2,(3,4,0))
TRIPLES = np.array(list(product(range(len(START)),range(len(LATER)),range(len(LATER)))))
SIZE = np.sum(TRIPLES>=[3,2,2],axis=1)
assert len(TRIPLES)==960 and (SIZE==0).sum()==12


def branches(x):
    """Store each rule's actual reached decisions. No sensor after the chosen time enters a node."""
    def node(k,observed,minute):
        axis,a,b = k
        if axis<0:
            return np.full(observed.shape[:-1],a,np.uint8)
        index = 5*minute+axis
        signal = observed[...,index]
        if axis==0:
            signal = signal-observed[...,index-5]
        return np.where(signal>0,b,a).astype(np.uint8)
    first = np.stack([node(k,x[:,0],0) for k in START],axis=1)
    middle = np.stack([node(k,x[:,::2],1) for k in LATER],axis=-1)
    end = np.stack([node(k,x,2) for k in LATER],axis=-1)
    rr = np.arange(len(x))[:,None]
    p,q,s = TRIPLES.T
    rank = first[:,p]
    reached = 2*rank+middle[rr,rank,q]
    return 2*reached+end[rr,reached,s]


def replay(rule,features):
    """Independent single-trajectory reading of the chosen rule."""
    branch = 0
    for t,(options,number) in enumerate(zip((START,LATER,LATER),TRIPLES[rule])):
        axis,low,high = options[number]
        signal = features[branch,5*t+axis] if axis>=0 else 0
        if axis==0:
            signal -= features[branch,5*(t-1)]
        action = high if signal>0 else low
        branch = (2*action if t==0 else branch+action if t==1 else 2*branch+action)
    return branch


def aggregate(history,arms,past):
    combined = []
    for ix in history.frame.iloc[past].groupby(["seed","world"],sort=True).indices.values():
        rows = past[ix]
        delta = history.delta[rows[:,None],arms[rows]].mean(axis=0)
        delta[...,0] *= 100/history.base[rows,:,0].mean(axis=0)
        combined.append(delta)
    assert len(combined)==10
    return np.stack(combined,axis=1)


def select(outcome,prices):
    excess = (outcome[...,1:]-LIMIT[1:])/SCALE[1:]
    quality = np.maximum(0,excess.max(axis=(1,2,3)))
    air = outcome[...,0].max(axis=(1,2))
    value = ((outcome/SCALE)*prices).sum(axis=(1,2,3))
    ids = np.arange(len(outcome))
    def rank(options,*scores):
        order = np.lexsort((options,SIZE[options],*[v[options].round(10) for v in reversed(scores)]))
        return int(options[order[0]])
    return dict(quality=rank(ids,quality,air),prices=rank(ids,value),
                constant=rank(ids[SIZE==0],quality,air)),(quality,air,value)


def weekly_price(price_records,context,cut):
    rows = price_records.query("context==@context and cutoff==@cut")
    # Pooled multiplier updates in e672 broadcast the same vector to each of ten groups.
    values = []
    for end in prior.nearby.ENDS:
        candidates = rows.loc[rows.end==end,FIELDS].to_numpy()
        np.testing.assert_array_equal(candidates,np.broadcast_to(candidates[0],candidates.shape))
        values.append(candidates[0])
    prices = np.stack(values)
    assert np.isclose(prices.sum()*10,1)
    return prices


def run(root,pilot):
    bank,cuts,_ = prior.nearby.load(root)
    x,context = native(root,bank)
    extra,base = neutral_days(root)
    p = pd.read_csv(HERE.parent/"e686/prices.csv")
    logs,records = [],[]
    for c,donor in enumerate(read(root)):
        joined,sensors = augment(bank,x,donor,extra,base)
        days = pd.to_datetime(joined.frame.day)
        admissible = joined.frame.stage.isin(("fit","aux"))
        arms = branches(sensors)
        for cut,r in bank.frame.groupby(cuts).indices.items():
            rows = r[context[r]==c]
            if pilot:
                rows = rows[(bank.frame.seed.to_numpy()[rows]==11)&(bank.frame.stage.to_numpy()[rows]=="check")]
            if not len(rows):
                continue
            past = np.flatnonzero(admissible & (days+pd.Timedelta(days=1)<pd.Timestamp(cut)))
            n = joined.frame.iloc[past].query("active").day.nunique()
            chosen = dict.fromkeys(MODES,0)
            if n>=2:
                costs = aggregate(joined,arms,past)
                chosen,diagnostics = select(costs,weekly_price(p,c,cut))
                if pilot:
                    # Independently follow each winning rule on all historical rows of one group.
                    rr = past[(joined.frame.seed.to_numpy()[past]==11)&(joined.frame.world.to_numpy()[past]=="refit")]
                    gidx = sorted(joined.frame.iloc[past].groupby(["seed","world"]).groups).index((11,"refit"))
                    for rule in set(chosen.values()):
                        decision = [replay(rule,sensors[i]) for i in rr]
                        direct = joined.delta[rr,decision].mean(axis=0)
                        direct[:,0] *= 100/joined.base[rr,:,0].mean(axis=0)
                        np.testing.assert_allclose(direct,costs[rule,gidx],atol=1e-9)
            for method,rule in chosen.items():
                if pilot:
                    np.testing.assert_array_equal(arms[rows,rule],[replay(rule,sensors[i]) for i in rows])
                logs.append(bank.frame.iloc[rows][KEY+["active"]].assign(row=rows,mode=method,context=c,
                                        cutoff=cut,rule=rule,arm=arms[rows,rule]))
                info = dict(zip(("quality_excess","worst_air_pct","weighted_score"),
                                [a[rule] for a in diagnostics])) if n>=2 else {}
                records.append(dict(mode=method,context=c,cutoff=cut,days=n,rule=rule,
                                    first=START[TRIPLES[rule,0]],middle=LATER[TRIPLES[rule,1]],
                                    last=LATER[TRIPLES[rule,2]])|info)
        print(f"context {c} processed",flush=True)
    decisions = pd.concat(logs)
    if pilot:
        assert decisions.groupby("mode").size().eq(120).all()
        print("seed 11 historical costs and check decisions verified")
        return
    assert not decisions.duplicated(["row","mode"]).any()
    assert decisions.groupby("mode").size().eq(len(bank.frame)).all()
    metrics,passed = score(bank,decisions)
    six = verify_endpoints(root,decisions,metrics)
    print(passed.groupby(["mode","control"])[["fit","check","both"]].sum().to_string())
    for name,df in (("metrics",metrics),("by_seed",passed),("six_conditions",six),
                    ("rules",pd.DataFrame(records)),("decisions",decisions)):
        df.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    run(args.root,args.pilot)
