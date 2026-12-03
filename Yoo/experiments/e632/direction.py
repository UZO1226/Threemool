"""Learn matched three-stage rules with relative and delivered-flow action labels."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e630 import quorum

joint = quorum.joint
MODES = {"original":(), "at60":(1,), "at75":(2,), "both":(1,2)}


def orientations(bank,root):
    reverse = [np.zeros_like(allowed) for allowed in bank.available]
    counts = []
    for key,idx in bank.frame.groupby(joint.KEY).indices.items():
        seed,stage,world = key
        with np.load(root/joint.menus.first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            np.testing.assert_array_equal(f["day"],bank.frame.day.to_numpy()[idx])
            np.testing.assert_array_equal(f["member"],bank.frame.member.to_numpy()[idx])
            tr = f["original"]
        rr = np.arange(len(idx))
        for j in range(3):
            step = bank.frame.start.to_numpy()[idx]+j
            flow = tr[:,rr,step,0].T[rr[:,None],bank.nodes[j+1][idx]]
            change = flow[:,1::2]-flow[:,::2]
            live = bank.available[j][idx]
            np.testing.assert_array_equal(live,change!=0)
            reverse[j][idx] = change<0
            unique = bank.distinct[j][idx]
            counts.append(dict(zip(joint.KEY,key)) | dict(slot=45+15*j,
                          increase=int(((change>0)&unique).sum()),decrease=int(((change<0)&unique).sum())))
    assert not reverse[0].any()
    return reverse,counts


def routes(bank,rows,options,reverse,ordered):
    actions = [[joint.choices(bank,rows,j,rule) for rule in seq] for j,seq in enumerate(options)]
    for j in ordered:
        actions[j] = [np.logical_xor(bit,reverse[j][rows]) for bit in actions[j]]
    for a,b,c in product(*[range(len(seq)) for seq in options]):
        prefix = joint.advance(actions[1][b],actions[0][a][:,0].astype(int))
        leaf = joint.advance(actions[2][c],prefix)
        yield (a,b,c),leaf,bank.nodes[3][rows,leaf]


def fit_policy(bank,rows,options,reverse,ordered):
    _,measure = quorum.summary(bank,rows)
    best,winning = None,None
    for choice,leaf,rank in routes(bank,rows,options,reverse,ordered):
        _,_,v,air = measure(rank)
        switches = (leaf//4+(leaf//2)%2+leaf%2).sum()
        splits = sum(seq[i].field>=0 for seq,i in zip(options,choice))
        score = (max(v),air,switches,splits)
        if best is None or score<best:
            best,winning = score,choice
    return winning


def ceiling(bank,options,reverse,ordered,mode):
    records = {}
    for stage in ("fit","check"):
        rows = np.flatnonzero(bank.frame.stage==stage)
        groups,measure = quorum.summary(bank,rows)
        for choice,_,rank in routes(bank,rows,options,reverse,ordered):
            raw,saving,_,_ = measure(rank)
            good = ((saving>=.5-1e-9)&(raw[...,1:]<=joint.LIMIT[1:]+1e-9).all(axis=-1)).all(axis=1)
            seeds = [seed for seed in range(10,15) if all(good[i] for i,k in enumerate(groups) if k[0]==seed)]
            record = records.setdefault(choice,dict(mode=mode,a=choice[0],b=choice[1],c=choice[2]))
            record[stage] = "|".join(map(str,seeds))
            if stage=="fit":
                record["s12_raw_day"] = saving[groups.index((12,"fit","raw")),0]
    return list(records.values())


def run(root,pilot):
    bank = joint.load(root)
    reverse,counts = orientations(bank,root)
    frame = bank.frame
    fit = frame.stage=="fit"
    cutoffs = pd.to_datetime(frame.day.where(fit,frame.loc[~fit,"day"].min()))
    cutoffs -= pd.to_timedelta(cutoffs.dt.weekday,unit="D")
    old = pd.read_csv(joint.HERE/"decisions.csv").set_index(joint.KEY+joint.ID)
    dates = frame.day.to_numpy(dtype="datetime64[D]")
    logs,rules,limits,metrics = [],[],[],[]
    for date,current in frame.groupby(cutoffs).indices.items():
        donors = np.flatnonzero(fit & (dates+1<np.datetime64(date.date())))
        supported = len(np.unique(dates[donors]))>=2
        options = [joint.candidates(bank,donors,j) if supported else [joint.KEEP] for j in range(3)]
        rows = current[frame.seed.to_numpy()[current]==11] if pilot else current
        for mode,order in MODES.items():
            winner = fit_policy(bank,donors,options,reverse,order) if supported else (0,0,0)
            selected = [[opts[i]] for opts,i in zip(options,winner)]
            _,leaf,rank = next(routes(bank,rows,selected,reverse,order if supported else ()))
            record = frame.iloc[rows][joint.KEY+joint.ID].copy()
            if mode=="original":
                previous = old.loc[pd.MultiIndex.from_frame(record)]
                np.testing.assert_array_equal(rank,previous.joint)
                np.testing.assert_array_equal(leaf//2,previous.prefix)
            logs.append(record.assign(row=rows,cutoff=str(date.date()),mode=mode,leaf=leaf,rank=rank))
            for j,(r,) in enumerate(selected):
                rules.append(dict(cutoff=str(date.date()),mode=mode,slot=45+15*j,
                                  field="constant" if r.field<0 else joint.FIELDS[r.field],
                                  threshold=r.value,above=r.above,ordered=supported and j in order,
                                  days=len(np.unique(dates[donors]))))
            if not pilot and (~fit.iloc[current]).any():
                limits.extend(ceiling(bank,options,reverse,order,mode))
    decisions = pd.concat(logs)
    for key,g in decisions.groupby(joint.KEY+["mode"]):
        rows = g.row.to_numpy()
        for j,end in enumerate(joint.ENDS):
            delta = bank.delta[rows,g["rank"],j].mean(axis=0)
            saving = -100*delta[0]/bank.base[rows,j,0].mean()
            half = saving>=.5-1e-9 and (delta[1:]<=joint.LIMIT[1:]+1e-9).all()
            metrics.append(dict(zip(joint.KEY+["mode"],key)) | dict(end=end,saving=saving,half=half) |
                           dict(zip(joint.menus.first.FIELDS,delta)))
    report = pd.DataFrame(metrics)
    print(report.groupby(["mode","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        for name,data in (("decisions",decisions.drop(columns="row")),("rules",rules),("metrics",report),
                          ("directions",counts),("ceiling",limits)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
