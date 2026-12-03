"""Compare all-seed and four-seed criteria on the same chronological sensor policies."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e629 import joint


def routes(bank, rows, options):
    actions = [[joint.choices(bank,rows,j,r) for r in seq] for j,seq in enumerate(options)]
    for a,b,c in product(*[range(len(seq)) for seq in options]):
        prefix = joint.advance(actions[1][b],actions[0][a][:,0].astype(int))
        leaf = joint.advance(actions[2][c],prefix)
        yield (a,b,c), leaf, bank.nodes[3][rows,leaf]


def summary(bank, rows):
    groups = bank.frame.iloc[rows].groupby(joint.KEY, sort=False).indices
    labels = list(groups)
    assert len({k[1] for k in labels})==1
    starts = np.array([indices[0] for indices in groups.values()])
    count = np.array([len(indices) for indices in groups.values()])
    np.testing.assert_array_equal(starts, np.r_[0,np.cumsum(count)[:-1]])
    volumes = np.add.reduceat(bank.base[rows,:,0],starts,axis=0)/count[:,None]
    def measure(rank):
        avg = np.add.reduceat(bank.delta[rows,rank],starts,axis=0)/count[:,None,None]
        raw = avg.copy()
        avg[...,0] *= 100/volumes
        norm = (avg-joint.LIMIT)/joint.SCALE
        order = np.argsort([k[0] for k in labels],kind="stable")
        assert sorted(k[0] for k in labels)==list(np.repeat(range(10,15),2))
        violations = np.maximum(0.,norm[order].reshape(5,2,2,4).max(axis=(1,2,3))).round(10)
        return raw,-avg[...,0],violations,round(norm[...,0].max(),10)
    return labels,measure


def run(root, pilot):
    bank = joint.load(root)
    dates = bank.frame.day.to_numpy(dtype="datetime64[D]")
    fit = bank.frame.stage.to_numpy()=="fit"
    old = pd.read_csv(joint.HERE/"decisions.csv").set_index(joint.KEY+joint.ID)
    cutoff = pd.to_datetime(bank.frame.day.where(fit,bank.frame.day[~fit].min()))
    cutoff -= pd.to_timedelta(cutoff.dt.weekday,unit="D")
    records,learned,upper,metrics = [],[],[],[]
    for date,ids in bank.frame.groupby(cutoff).indices.items():
        rows = np.flatnonzero(fit & (dates+1<np.datetime64(date.date())))
        is_check = (~fit[ids]).any()
        if pilot and not is_check:
            continue
        supported = len(np.unique(dates[rows]))>=2
        opts = [joint.candidates(bank,rows,j) if supported else [joint.KEEP] for j in range(3)]
        winners = {name:(0,0,0) for name in ("four","five")}
        best = {}
        if supported:
            _,measure = summary(bank,rows)
            for choice,leaf,rank in routes(bank,rows,opts):
                _,_,v,air = measure(rank)
                four = np.sort(v)[-2]
                assert four==min(np.delete(v,i).max() for i in range(5))
                switches = int((leaf//4+(leaf//2)%2+leaf%2).sum())
                splits = sum(opts[j][i].field>=0 for j,i in enumerate(choice))
                common = (max(v),air,switches,splits)
                for name,key in (("five",common),("four",(four,*common))):
                    if name not in best or key<best[name]:
                        best[name],winners[name] = key,choice
        for name,choice in winners.items():
            rules = [seq[i] for seq,i in zip(opts,choice)]
            policy = [[r] for r in rules]
            _,leaf,rank = next(routes(bank,ids,policy))
            frame = bank.frame.iloc[ids][joint.KEY+joint.ID].copy()
            if name=="five":
                existing = old.loc[pd.MultiIndex.from_frame(frame)]
                np.testing.assert_array_equal(rank,existing.joint)
                np.testing.assert_array_equal(leaf//2,existing.prefix)
            records.append(frame.assign(row=ids,cutoff=str(date.date()),method=name,leaf=leaf,rank=rank))
            for j,r in enumerate(rules):
                learned.append(dict(cutoff=str(date.date()),method=name,slot=45+15*j,option=choice[j],
                                    field="constant" if r.field<0 else joint.FIELDS[r.field],threshold=r.value,
                                    above=r.above,days=len(np.unique(dates[rows]))))
        if is_check:
            verdict = {}
            for stage, subset in (("fit",np.flatnonzero(fit)),("check",np.flatnonzero(~fit))):
                _,evaluate = summary(bank,subset)
                for choice,_,rank in routes(bank,subset,opts):
                    raw,saving,_,_ = evaluate(rank)
                    passed = (saving>=.5-1e-9) & (raw[...,1:]<=joint.LIMIT[1:]+1e-9).all(axis=-1)
                    seeds = passed.reshape(5,2,2).all(axis=(1,2))
                    verdict[stage,choice] = set(np.arange(10,15)[seeds])
            for choice in product(*[range(len(seq)) for seq in opts]):
                left,right = (verdict[stage,choice] for stage in ("fit","check"))
                upper.append(dict(zip(("a","b","c"),choice)) | dict(fit=len(left),check=len(right),joint=len(left&right),
                                fit_seeds="|".join(map(str,sorted(left))),check_seeds="|".join(map(str,sorted(right)))))
    decisions = pd.concat(records)
    for ids,g in decisions.groupby(joint.KEY+["method"]):
        rows,rank = g.row.to_numpy(),g["rank"].to_numpy()
        for j,end in enumerate(joint.ENDS):
            avg = bank.delta[rows,rank,j].mean(axis=0)
            saving = -100*avg[0]/bank.base[rows,j,0].mean()
            passed = saving>=.5-1e-9 and (avg[1:]<=joint.LIMIT[1:]+1e-9).all()
            metrics.append(dict(zip(joint.KEY+["method"],ids)) | dict(end=end,saving=saving,half=passed) |
                           dict(zip(joint.menus.first.FIELDS,avg)))
    report = pd.DataFrame(metrics)
    print(report.groupby(["method","stage","end"]).half.sum().unstack(["stage","end"]))
    ceilings = pd.DataFrame(upper)
    print(ceilings[["fit","check","joint"]].max())
    if not pilot:
        for fname,data in (("decisions",decisions.drop(columns="row")),("rules",learned),("metrics",report),("ceiling",ceilings)):
            pd.DataFrame(data).to_csv(HERE/f"{fname}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
