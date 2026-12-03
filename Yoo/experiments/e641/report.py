"""Score paired physical trajectories and the attainable menu at both endpoints."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from midpoint import HERE, PROJECT, SIGNALS, first, source, verify


def report(root):
    decisions = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(first.KEY)
    metrics, events, bounds, witnesses, hashes = [], [], [], [], []
    for key in decisions.groups:
        seed,stage,world = key
        tags = dict(zip(first.KEY,key))
        days,members,code,bits,ends,refs,off = source(root,*key,decisions)
        file = root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz"
        with np.load(file) as f:
            trace, signal = f["trace"],f["signals"]
            np.testing.assert_array_equal(f["day"],days)
            np.testing.assert_array_equal(f["member"],members)
            np.testing.assert_array_equal(f["code"],code)
            np.testing.assert_array_equal(f["ends"],ends)
        verify(trace,signal,code,ends,refs)
        # Reconstruct the full PI request using pre-fork sensor history and the archived base command.
        active_rows = np.flatnonzero(code)
        tick = 15+6*((code[active_rows]-1)//3)
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as tree:
            base_at_fork = tree["actions"][1+(bits[active_rows,0]%2),active_rows,4]
        now = trace[active_rows,tick-1,1].astype(np.float32).astype(float)
        previous = trace[active_rows,tick-2,1].astype(np.float32).astype(float)
        goal = np.clip(trace[active_rows,tick-1,0]+4000*(now-previous)+1600*(now-3.2),0,9000)
        target = base_at_fork+np.clip(goal-base_at_fork,-450,450)
        target = np.where(target==base_at_fork,signal[active_rows,0],target)
        np.testing.assert_allclose(signal[active_rows,1],target,atol=.001,rtol=0)
        hashes.append(f"{sha256(file.read_bytes()).hexdigest()}  {file.relative_to(root)}")
        traces = np.concatenate((refs,trace[None]))
        candidates = ("low","high","mid")
        effect = first.prefix.step.capacity.contributions(traces,off)
        raw = []
        for j,end in enumerate(first.ENDS):
            baseline = first.costs(off,end)
            costs = np.stack([first.costs(path,end) for path in traces],axis=1)
            delta = costs-baseline[:,None,:]
            totals = delta.mean(axis=0)
            for name,vals in zip(candidates,totals):
                saving = -100*vals[0]/baseline[:,0].mean()
                passed = saving>=.5-1e-9 and (vals[1:]<=np.array([0,0,.05])+1e-9).all()
                metrics.append(tags|dict(method=name,end=end,saving=saving,half=passed)|dict(zip(first.FIELDS,vals)))
            delta[...,0] *= 100/baseline[:,0].mean()
            np.testing.assert_allclose(delta/len(days),effect[:,:,j,:],atol=1e-8,rtol=0)
            raw.append(costs)
        for r in np.flatnonzero(code):
            row = tags|dict(day=days[r],member=members[r])|dict(zip(SIGNALS,signal[r]))
            row["eligible"] = ends[r,0]<ends[r,1]
            row["interior"] = ends[r,0]+1e-6<row["sent"]<ends[r,1]-1e-6
            for label,vals in zip(("day","morning"),raw):
                row[label+"_mid_minus_low"] = vals[r,2,0]-vals[r,0,0]
                row[label+"_mid_minus_high"] = vals[r,2,0]-vals[r,1,0]
            events.append(row)
        direct = []
        for j,end in enumerate(first.ENDS):
            base = first.costs(off,end)
            d = (raw[j]-base[:,None])/len(days)
            d[...,0] *= 100/base[:,0].mean()
            direct.append(d)
        direct = np.concatenate(direct,axis=-1)
        rr = np.arange(len(days))
        for width in (2,3):
            penalty = np.zeros((len(days),width),bool)
            if width==3:
                penalty[:,2] = (trace!=refs[0]).any(axis=(1,2)) & (trace!=refs[1]).any(axis=(1,2))
            pick, n = first.prefix.omissions.solve(effect[:,:width],penalty)
            other = first.verify.replacements(direct[:,:width],np.ones_like(penalty),penalty)
            assert n==other
            bounds.append(tags|dict(width=width,possible=pick is not None,min_new=n))
            if pick is None:
                continue
            actual = traces[pick,rr]
            assert n == penalty[rr,pick].sum()
            for end in first.ENDS:
                base = first.costs(off,end).mean(axis=0)
                vals = first.costs(actual,end).mean(axis=0)-base
                saving = -100*vals[0]/base[0]
                assert saving>=.5-1e-8 and (vals[1:]<=np.array([0,0,.05])+1e-8).all()
            for d,m,k in zip(days,members,pick):
                witnesses.append(tags|dict(width=width,day=d,member=m,arm=candidates[k]))
    ans = pd.DataFrame(bounds)
    pivot = ans.pivot(index=first.KEY,columns="width",values="possible")
    assert (pivot[2]<=pivot[3]).all()
    print(ans.groupby(["width","seed","stage"]).possible.all().unstack("stage"))
    for name,rows in (("metrics",metrics),("events",events),("bounds",bounds),("witness",witnesses)):
        pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    report(Path(sys.argv[1]))
