"""Compare additional air and counterfactual FCSRL risk on the same guarded menus."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e632 import direction

joint = direction.joint
EXTRA = ("gap","risk","risk_per_unit")


def features(bank,root):
    arrays = {f:[np.zeros(g.shape) for g in bank.available] for f in EXTRA}
    for (seed,stage,world),idx in bank.frame.groupby(joint.KEY).indices.items():
        suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
        with np.load(root / joint.menus.first.prefix.PROJECT / suffix) as saved:
            masks,tr = saved["masks"],saved["original"]
            np.testing.assert_array_equal(saved["day"],bank.frame.day.to_numpy()[idx])
            np.testing.assert_array_equal(saved["member"],bank.frame.member.to_numpy()[idx])
        with np.load(root/"e416_four_flow_choices"/suffix) as tree:
            actions = tree["actions"]
            np.testing.assert_array_equal(tree["day"],bank.frame.day.to_numpy()[idx])
            np.testing.assert_array_equal(tree["member"],bank.frame.member.to_numpy()[idx])
        rr = np.arange(len(idx))[:,None]
        for j in range(3):
            width = 2**(j+1)
            prefix = masks[rr,bank.nodes[j][idx]]%width
            values = actions[width-1+prefix,rr]
            lo,hi,low_score,high_score,_ = values.transpose(2,0,1)
            step = bank.frame.start.to_numpy()[idx,None]+j
            branches = tr[bank.nodes[j+1][idx],rr,step,0]
            ordered = np.sort(branches.reshape(len(idx),-1,2),axis=-1)
            live = bank.available[j][idx]
            np.testing.assert_array_equal(ordered[...,0][live],lo[live])
            np.testing.assert_array_equal(ordered[...,1][live],hi[live])
            gap = np.where(live,hi-lo,0.)
            gain = np.where(live,low_score-high_score,0.)
            assert np.isfinite(gap).all() and np.isfinite(gain).all()
            for value,f in ((gap,"gap"),(gain,"risk"),(np.divide(9000*gain,gap,out=np.zeros_like(gap),where=gap>0),"risk_per_unit")):
                arrays[f][j][idx] = value
    return {f:replace(bank,features=[np.concatenate((x,v[...,None]),axis=-1) for x,v in zip(bank.features,extra)])
            for f,extra in arrays.items()}


def run(root,pilot):
    baseline = joint.load(root)
    banks = {"sensors":baseline,**features(baseline,root)}
    reverse,_ = direction.orientations(baseline,root)
    frame = baseline.frame
    fit = frame.stage=="fit"
    dates = frame.day.to_numpy(dtype="datetime64[D]")
    cutoffs = pd.to_datetime(frame.day.where(fit,frame.loc[~fit,"day"].min()))
    cutoffs -= pd.to_timedelta(cutoffs.dt.weekday,unit="D")
    old = pd.read_csv(direction.HERE/"decisions.csv").query("mode=='both'").set_index(joint.KEY+joint.ID)
    logs,rules,limits,metrics = [],[],[],[]
    for date,current in frame.groupby(cutoffs).indices.items():
        rows = current[frame.seed.to_numpy()[current]==11] if pilot else current
        donors = np.flatnonzero(fit & (dates+1<np.datetime64(date.date())))
        days = np.unique(dates[donors])
        for name,bank in banks.items():
            opts = [joint.candidates(bank,donors,j) if len(days)>=2 else [joint.KEEP] for j in range(3)]
            order = (1,2) if len(days)>=2 else ()
            ids = direction.fit_policy(bank,donors,opts,reverse,order) if order else (0,0,0)
            seq = [[options[i]] for options,i in zip(opts,ids)]
            _,leaf,rank = next(direction.routes(bank,rows,seq,reverse,order))
            rec = frame.iloc[rows][joint.KEY+joint.ID].copy()
            if name=="sensors":
                reference = old.loc[pd.MultiIndex.from_frame(rec)]
                np.testing.assert_array_equal(leaf,reference.leaf)
                np.testing.assert_array_equal(rank,reference["rank"])
            logs.append(rec.assign(row=rows,cutoff=str(date.date()),method=name,leaf=leaf,rank=rank))
            for j,(r,) in enumerate(seq):
                field = "constant" if r.field<0 else (*joint.FIELDS,name)[r.field]
                rules.append(dict(method=name,cutoff=str(date.date()),slot=45+15*j,field=field,threshold=r.value,
                                  above=r.above,days=len(days)))
            if not pilot and (~fit.iloc[current]).any():
                limits.extend(direction.ceiling(bank,opts,reverse,order,name))
    decisions = pd.concat(logs)
    for key,g in decisions.groupby(joint.KEY+["method"]):
        rows = g.row.to_numpy()
        for j,end in enumerate(joint.ENDS):
            delta = baseline.delta[rows,g["rank"],j].mean(axis=0)
            saving = -100*delta[0]/baseline.base[rows,j,0].mean()
            passed = saving>=.5-1e-9 and (delta[1:]<=joint.LIMIT[1:]+1e-9).all()
            metrics.append(dict(zip(joint.KEY+["method"],key)) | dict(end=end,saving=saving,half=passed) |
                           dict(zip(joint.menus.first.FIELDS,delta)))
    report = pd.DataFrame(metrics)
    print(report.groupby(["method","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        for name,data in (("decisions",decisions.drop(columns="row")),("rules",rules),("metrics",report),("ceiling",limits)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
