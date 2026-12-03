"""Count necessary first-flow changes before and after two training dates mature."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e625 import first


def run(root, pilot):
    source = pd.read_csv(HERE.parent/"e638/decisions.csv")
    dates = np.unique(source.loc[source.stage=="fit","day"].to_numpy(dtype="datetime64[D]"))
    counts = pd.read_csv(HERE.parent/"e638/rules.csv").query("scope=='pooled'").set_index("cutoff").days
    prev = pd.read_csv(HERE.parent/"e638/bounds.csv").set_index(first.KEY+["method"])
    free = pd.read_csv(HERE.parent/"e636/bounds.csv").query("locked==0").set_index(first.KEY)
    bounds, witnesses, metrics = [], [], []
    for key, group in source.groupby(first.KEY):
        seed, stage, world = key
        if pilot and seed != 11:
            continue
        with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            index = pd.MultiIndex.from_arrays([f["day"],f["member"]], names=first.ID)
            tr, off, code = f["original"], f["neutral"], f["code"]
        frame = group.set_index(first.ID).loc[index]
        cutoff = frame.cutoff.to_numpy(dtype="datetime64[D]")
        mature = (dates[:,None]+1 < cutoff).sum(axis=0)
        np.testing.assert_array_equal(mature,frame.cutoff.map(counts))
        cold = mature < 2
        assert stage=="fit" or not cold.any()
        rr = np.arange(len(frame))
        start = np.where(code,15+6*((code-1)//3),0)
        flows = tr[:,rr,start,0].T
        np.testing.assert_array_equal(np.ptp(flows,axis=1)>0,frame.live)
        terms = first.prefix.step.capacity.contributions(tr,off)
        direct = []
        for end in first.ENDS:
            base = first.costs(off,end)
            vals = np.stack([first.costs(path,end)-base for path in tr],axis=1)
            vals[...,0] *= 100/base[:,0].mean()
            direct.append(vals/len(rr))
        direct = np.concatenate(direct,axis=2)
        for method in ("local","pooled","original"):
            rank = np.where(frame[method].astype(bool),frame.high_rank,frame.low_rank)
            assert not frame[method].to_numpy()[cold].any()
            changed = flows != flows[rr,rank,None]
            masks = {"all":np.ones(len(rr),bool),"cold":cold,"trained":~cold}
            for name, region in masks.items():
                tag = dict(zip(first.KEY,key)) | dict(method=method,region=name)
                penalty = changed & region[:,None]
                # The input has only the five uncorrected physical traces. Use their full width.
                pick, minimum = first.count_edits(terms,direct,penalty,rank,True)
                assert (pick is not None) == free.loc[key,"feasible"]
                frozen = minimum == 0
                if name=="all" or (stage=="check" and name=="trained"):
                    assert frozen == prev.loc[(*key,method),"feasible"]
                if stage=="check" and name=="cold":
                    assert frozen == free.loc[key,"feasible"]
                bounds.append(tag|dict(minimum=minimum,locked_possible=frozen,
                                       days=len(np.unique(index.get_level_values("day")[region])),
                                       live=int((frame.live.to_numpy() & region).sum())))
                if pick is None:
                    continue
                high = flows[rr,pick]>flows.min(axis=1)
                assert ((high!=frame[method].to_numpy(bool)) & region).sum()==minimum
                for end in first.ENDS:
                    base = first.costs(off,end).mean(axis=0)
                    delta = first.costs(tr[pick,rr],end).mean(axis=0)-base
                    saving = -100*delta[0]/base[0]
                    assert saving >= .5-1e-8 and (delta[1:]<=np.array([0,0,.05])+1e-8).all()
                    metrics.append(tag|dict(end=end,saving=saving)|dict(zip(first.FIELDS,delta)))
                for i, (d,m) in enumerate(index):
                    witnesses.append(tag|dict(day=d, member=m, rank=pick[i], cold=cold[i],
                                             initial_high=bool(frame[method].iloc[i]), chosen_high=high[i]))
    result = pd.DataFrame(bounds)
    v = result.pivot(index=first.KEY+["method"],columns="region",values="minimum").dropna()
    assert (v.cold+v.trained<=v["all"]).all()
    seeds = result.groupby(["method","region","seed","stage"]).locked_possible.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(seeds.groupby(["method","region"]).sum())
    if not pilot:
        for name, data in (("bounds",result),("seeds",seeds.reset_index()),("metrics",metrics),("witness",witnesses)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    run(a.root,a.pilot)
