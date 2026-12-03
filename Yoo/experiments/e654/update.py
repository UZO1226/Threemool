"""Cross the training dates for the observation partitions and the action values."""
from argparse import ArgumentParser
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e653 import feedback_program as fb

prev, policy = fb.prev, fb.policy
FIRST = np.array(list(product(range(4), repeat=4)))
LAST = fb.cluster.LATE
CUT = {11:"2021-07-19",12:"2021-07-26"}


def labels(obs, later, date, centers):
    x, ready = prev.states(obs,centers[0],date)
    y, later_ready = prev.states(later.reshape(-1,5),centers[1],date)
    assert ready and later_ready
    return x,y.reshape(-1,3)


def align(old, new, eligible):
    pairs = np.zeros((4,4),int)
    np.add.at(pairs,(new[eligible],old[eligible]),1)
    mappings = np.array(list(permutations(range(4))))
    scores = pairs[np.arange(4),mappings].sum(axis=1)
    winners = mappings[scores==scores.max()]
    i,j = linear_sum_assignment(pairs,maximize=True)
    assert pairs[i,j].sum()==scores.max()
    return winners[0], dict(samples=int(pairs.sum()),matched=int(scores.max()),ties=len(winners))


def choose(x,y,a,b):
    p = a[x]
    use = p<3
    arms = np.full(len(x),6)
    arms[use] = 2*p[use] + b[y[use,p[use]]]
    return arms


def run(root,pilot):
    data, obs, _, novel = prev.load(root)
    later = fb.cluster.histories(root,data)[1]
    frame = data.frame
    dates = pd.to_datetime(frame.day)
    train = {n:np.flatnonzero(frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<cut)) for n,cut in CUT.items()}
    assert all(frame.iloc[r].day.nunique()==n for n,r in train.items())
    assert set(frame.iloc[np.setdiff1d(train[12],train[11])].day)=={"2021-07-22"}
    assert frame.loc[frame.stage=="check","day"].min()>CUT[12]
    centers = pd.read_csv(HERE.parent/"e647/centers.csv").query("method=='both'")
    states = {n:labels(obs,later,cut,[centers[centers.minute==m].groupby("cutoff") for m in (45,60)])
              for n,cut in CUT.items()}
    train_mask = np.isin(np.arange(len(frame)),train[11])
    eligible = (train_mask & data.unique[:,1],train_mask[:,None] & data.unique & (data.y[:,:,-1]>0))
    maps,alignments = [],[]
    for minute,old,new,used in zip((45,60),states[11],states[12],eligible):
        mapping,stats = align(old,new,used)
        maps.append(mapping)
        alignments.append(dict(minute=minute,new_to_old="".join(map(str,mapping)),**stats))
    fitted,rules,configs = {},[],{}
    hist = pd.read_csv(HERE.parent/"e653/rules.csv",dtype={"early":str,"late":str}).query("width==4").set_index("cutoff")
    for n,(x,y) in states.items():
        for m,r in train.items():
            a,b = fb.fit(data,r,x,y,FIRST,LAST)
            name = f"centers{n}_outcomes{m}"
            rules.append(dict(config=name,first="".join(map(str,a)),last="".join(map(str,b))))
            if n==m:
                assert (rules[-1]["first"],rules[-1]["last"])==tuple(hist.loc[CUT[n],["early","late"]])
                fitted[n] = a,b
            configs[name] = choose(x,y,a,b)
    for source,target in ((11,12),(12,11)):
        p,q = maps if source==11 else [np.argsort(v) for v in maps]
        x,y = states[target]
        a,b = fitted[source]
        configs[f"fixed{source}_centers{target}"] = choose(p[x],q[y],a,b)
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    ref = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    orig = pd.read_csv(HERE.parent/"e653/decisions.csv").query("width==4 and stage=='check'").set_index(policy.KEY+policy.ID)
    scores = pd.read_csv(HERE.parent/"e653/metrics.csv").query("width==4 and method=='sensor'").set_index(policy.KEY+["end"])
    records,decisions = [],[]
    for key, rows in frame.groupby(policy.KEY).indices.items():
        if key[1]!="check" or (pilot and key[0]!=11):
            continue
        days,members,paths,neutral,_,_ = prev.options.cell(root,key,calendar,ref)
        np.testing.assert_array_equal(days,frame.iloc[rows].day)
        np.testing.assert_array_equal(members,frame.iloc[rows].member)
        tag = dict(zip(policy.KEY,key))
        for name,arms in configs.items():
            selection = arms[rows]
            physical = paths[np.array(prev.MENU)[selection],np.arange(len(rows))]
            log = frame.iloc[rows].assign(config=name,arm=selection,novel=(selection==6)&novel[rows])
            if name=="centers12_outcomes12":
                np.testing.assert_array_equal(orig.loc[pd.MultiIndex.from_frame(log[policy.KEY+policy.ID]),"arm"],selection)
            decisions.append(log)
            for rec in fb.cluster.metrics(data,rows,np.eye(7)[selection],tag|dict(config=name)):
                def direct(trace):
                    a,n,d = trace[:,:rec["end"],:].transpose(2,0,1)
                    return np.array([a.sum(axis=1).mean()/4,(n>4).sum(axis=1).mean()*15,
                                     (d>2).sum(axis=1).mean()*15,n.mean()])
                baseline = direct(neutral)
                difference = direct(physical)-baseline
                fields = policy.first.FIELDS+["saving"]
                np.testing.assert_allclose([*difference,-100*difference[0]/baseline[0]],[rec[k] for k in fields],atol=1e-8)
                if name=="centers12_outcomes12":
                    np.testing.assert_allclose([rec[k] for k in fields],scores.loc[(*key,rec["end"]),fields].to_numpy(float),atol=1e-8)
                records.append(rec)
    table,logs = pd.DataFrame(records),pd.concat(decisions)
    print(table.groupby(["config","end"]).half.sum().unstack())
    print(logs.groupby("config").agg(recovery=("arm",lambda v:(v==6).sum()),novel=("novel","sum")))
    if not pilot:
        for name,items in (("metrics",table),("decisions",logs),("rules",rules),("alignment",alignments)):
            pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
