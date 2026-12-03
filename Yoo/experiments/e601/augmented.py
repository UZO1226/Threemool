"""Learn a time-forward plan table using extra paired calibration dates."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e598 import table
from e600 import calibration as cal
from e600.opportunity import donors

part = table.part
METHODS = ("old_pooled","natural","balanced","balanced_limited")


def bank(root,seed):
    initial = table.history(root,seed)
    result = {"old_pooled":initial,"natural":[],"balanced":[]}
    for world,(old,delta,volume) in zip(("raw","refit"),initial):
        path = root/cal.PROJECT/f"s{seed}"/f"{world}.npz"
        frame,cost,base = cal.blocks(path)
        assert set(frame.day).isdisjoint(old.day)
        old = old.assign(training_weight=1.)
        for mode in ("natural","balanced"):
            take = frame.natural if mode=="natural" else np.ones(len(frame),bool)
            sub = frame[take].copy()
            per_state = sub.groupby(["day","member"]).parent.transform("size")
            sub = sub.assign(training_weight=1/per_state,world=world)
            np.testing.assert_allclose(sub.groupby("day").training_weight.sum(),5,rtol=0,atol=1e-10)
            result[mode].append((pd.concat([old,sub],ignore_index=True),np.concatenate([delta,cost[take]]),np.concatenate([volume,base[take]])))
    return result


def run(root,pilot):
    seeds = range(10,15)
    blocks = [bank(root,s) for s in seeds]
    ref = part.read(table.HERE/"decisions.csv").query("method=='pooled'").set_index(["seed","stage","world","day","member"])
    natural_days = donors(root,"natural")
    @lru_cache(None)
    def train(mode,cutoff):
        return table.learn([b[mode] for b in blocks],cutoff,"split")
    @lru_cache(None)
    def supported(cutoff,parent):
        mature = natural_days[(natural_days.day.to_numpy(dtype="datetime64[D]")+1<cutoff)&(natural_days.parent==parent)]
        return all(mature[mature.world==w].day.nunique()>=2 for w in ("raw","refit"))
    metrics,logs = [],[]
    for seed in seeds:
        for stage in ("fit","check"):
            frame,cases = part.load(root,seed,stage)
            first = frame.day.min()
            for world,case in zip(("raw","refit"),cases):
                day,member,masks,paths,off = case
                group = frame[frame.world==world].reset_index(drop=True)
                rr = np.arange(len(day))
                active = group.index[group.program.notna()].to_numpy()
                key = dict(seed=seed,stage=stage,world=world)
                for method in METHODS:
                    labels = np.zeros(len(rr),int)
                    for r in active:
                        row = group.iloc[r]
                        cutoff = part.late.gate.monday(np.datetime64(first if stage=="check" else day[r],"D"))
                        mode = "balanced" if method=="balanced_limited" else method
                        rules,dates,steps = train(mode,cutoff)
                        parent=int(row.parent)
                        col,cut,a,b = rules.get(parent,(-1,0.,0,0))
                        use = supported(cutoff,parent)
                        if method=="balanced_limited" and not use:
                            col,cut,a,b = -1,0.,0,0
                        labels[r] = a if col<0 or row[part.FIELDS[col]]<=cut else b
                        if method=="old_pooled":
                            assert labels[r]==ref.loc[(seed,stage,world,day[r],member[r]),"tail"]
                        logs.append(dict(**key,day=day[r],member=member[r],parent=parent,method=method,
                                         cutoff=str(cutoff),latest=dates[-1] if dates else "",days=len(dates),
                                         natural_support=use,col=col,threshold=cut,left=a,right=b,tail=labels[r]))
                    trace = paths[masks[labels,rr],rr]
                    metrics.extend(part.late.stump.score(trace,off,method,key))
                    if method=="balanced":
                        metrics.extend(part.late.stump.shuffle(masks,paths,off,labels,day,active,key))
                if pilot:
                    return
    pd.DataFrame(metrics).to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(logs).to_csv(HERE/"decisions.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,a.pilot)
