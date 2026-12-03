"""Learn a forward-only table of downstream guarded actions indexed by the initial plan."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e596 import partition as part
from e438.certificate import physical


def history(root,seed):
    frame,cases = part.load(root,seed,"fit")
    blocks = []
    for world,(_,_,masks,paths,off) in zip(part.late.tree.dose.pi.WORLDS,cases):
        rows = np.arange(len(off))
        deltas,bases = [],[]
        for end in (95,120):
            base = physical(off[:,:end])
            deltas.append(physical(paths[:,:,:end])[masks.T,rows[:,None]]-base[:,None,:])
            bases.append(base[:,0])
        blocks.append((frame[frame.world==world].copy(),np.stack(deltas,axis=2),np.stack(bases,axis=1)))
    return blocks


def candidate_rules(frame,scope,width=9):
    two_dates = lambda mask: frame.loc[mask].groupby("world").day.nunique().reindex(["raw","refit"],fill_value=0).min()>=2
    left = np.ones(len(frame),bool)
    yield (-1,0.),left,list(range(width)) if two_dates(left) else [0]
    if scope=="constant":
        return
    for col,name in enumerate(part.FIELDS):
        values = frame[name].to_numpy(float)
        cuts = np.quantile(values,[.25,.5,.75])
        if col==5:
            cuts = np.r_[cuts,np.nextafter(0.,-np.inf),0.]
        for cut in np.unique(cuts):
            side = values<=cut
            if two_dates(side) and two_dates(~side):
                yield (col,float(cut)),side,list(range(width))


def best_index(values):
    norm = (values-part.LIMIT)/part.late.tree.SCALE
    violation,air = part.late.tree.direct.scores(norm)
    least = violation.min()
    best = np.flatnonzero((violation==least)&(air==air[violation==least].min()))[0]
    return int(best),(violation[best],air[best])


def learn(donors,cutoff,scope):
    pieces,frames = [],[]
    for blocks in donors:
        for frame,delta,volume in blocks:
            previous = frame.day.to_numpy(dtype="datetime64[D]")+1<cutoff
            if not previous.any():
                return {},[],0
            f = frame[previous].reset_index(drop=True)
            if "training_weight" in f:
                weights = f.training_weight.to_numpy(float,copy=True)
                weights /= weights.sum()
                cost = delta[previous]*weights[:,None,None,None]
                cost[...,0] *= 100/(volume[previous]*weights[:,None]).sum(0)
            else:
                cost = delta[previous].copy()/len(f)
                cost[...,0] *= 100/volume[previous].mean(0)
            pieces.append(cost)
            frames.append(f)
    frame = pd.concat(frames,ignore_index=True)
    width = pieces[0].shape[1]
    costs = np.zeros((len(frame),width,len(pieces)*2,4))
    offset = 0
    for i,part_cost in enumerate(pieces):
        costs[offset:offset+len(part_cost),:,2*i:2*i+2] = part_cost
        offset += len(part_cost)
    days = sorted(frame.day.unique())
    assert np.datetime64(days[-1],"D")+1<cutoff
    total = costs[:,0].sum(0)
    menus = {}
    for parent,g in frame.dropna(subset=["parent"]).groupby("parent"):
        block = costs[g.index]
        actions,vectors = [],[]
        for (col,cut),side,ids in candidate_rules(g,scope,width):
            left = block[side].sum(0)
            right = block[~side].sum(0)
            for a in ids:
                for b in ([a] if col<0 else ids):
                    actions.append((col,cut,a,b))
                    vectors.append(left[a]+right[b])
        menus[int(parent)] = actions,np.stack(vectors)
    indices = {p:0 for p in menus}
    count = 0
    while True:
        _,best = best_index(total[None])
        changed = None
        for p,(_,values) in menus.items():
            trial = total-values[indices[p]]+values
            ix,score = best_index(trial)
            if score<best:
                best = score
                changed = p,ix
        if changed is None:
            break
        p,ix = changed
        values = menus[p][1]
        total += values[ix]-values[indices[p]]
        indices[p] = ix
        count += 1
    table = {p:menus[p][0][ix] for p,ix in indices.items()}
    # Independently reassemble the selected training costs.
    choices = np.zeros(len(frame),int)
    for p,(col,cut,a,b) in table.items():
        rows = frame.index[frame.parent==p]
        choices[rows] = a if col<0 else np.where(frame.loc[rows,part.FIELDS[col]]<=cut,a,b)
    np.testing.assert_allclose(costs[np.arange(len(frame)),choices].sum(0),total,atol=1e-9,rtol=0)
    return table,days,count


def run(root,pilot):
    seeds = list(range(10,15))
    bank = {s:history(root,s) for s in seeds}
    @lru_cache(None)
    def train(seed,cutoff,method):
        return learn(list(bank.values()) if method=="pooled" else [bank[seed]],cutoff,
                     "constant" if method=="constant" else "split")
    metrics,logs = [],[]
    for seed in seeds:
        for stage in ("fit","check"):
            frame,cases = part.load(root,seed,stage)
            first = frame.day.min()
            for world,case in zip(part.late.tree.dose.pi.WORLDS,cases):
                day,member,routes,paths,off = case
                group = frame[frame.world==world].reset_index(drop=True)
                active = group.index[group.program.notna()].to_numpy()
                rr = np.arange(len(day))
                key = dict(seed=seed,stage=stage,world=world)
                for method in ("keep","constant","sensor","pooled"):
                    labels = np.zeros(len(rr),int)
                    for r in active:
                        row = group.iloc[r]
                        cutoff = part.late.gate.monday(np.datetime64(first if stage=="check" else day[r],"D"))
                        table,dates,steps = ({},[],0) if method=="keep" else train(10 if method=="pooled" else seed,cutoff,method)
                        parent = int(row.parent)
                        col,cut,a,b = table.get(parent,(-1,0.,0,0))
                        labels[r] = a if col<0 or row[part.FIELDS[col]]<=cut else b
                        logs.append(dict(**key,method=method,day=day[r],member=member[r],parent=parent,
                                         cutoff=str(cutoff),latest=dates[-1] if dates else "",days=len(dates),
                                         updates=steps,col=col,threshold=cut,left=a,right=b,tail=labels[r]))
                    trace = paths[routes[labels,rr],rr]
                    metrics.extend(part.late.stump.score(trace,off,method,key))
                    if method=="sensor":
                        metrics.extend(part.late.stump.shuffle(routes,paths,off,labels,day,active,key))
                if pilot:
                    np.testing.assert_array_equal(labels.shape,(len(day),))
                    return
    pd.DataFrame(metrics).to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(logs).to_csv(HERE/"decisions.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    run(a.root,a.pilot)
