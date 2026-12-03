"""Compare plan-frequency and support-limited training on the same calibration days."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e601 import augmented as aug

part = aug.part
MODES = ("frequency","scarce")


def mature(frame,cutoff):
    return frame[frame.day.to_numpy(dtype="datetime64[D]")+1<cutoff]


def prepared(banks,cutoff,mode):
    natural = pd.concat([mature(f,cutoff) for b in banks for f,_,_ in b["natural"]])
    actual = pd.concat([mature(f,cutoff) for b in banks for f,_,_ in b["old_pooled"]])
    counts = actual.parent.value_counts(normalize=True)
    dates = natural.groupby(["parent","world"]).day.nunique().unstack(fill_value=0)
    supported = set(dates.index[dates.reindex(columns=["raw","refit"],fill_value=0).min(axis=1)>=2])
    training,shares = [],[]
    for b in banks:
        worlds = []
        for f,cost,base in b["balanced"]:
            use = f.day.to_numpy(dtype="datetime64[D]")+1<cutoff
            frame = f[use].copy().reset_index(drop=True)
            weight = np.ones(len(frame))
            extra = frame.natural.notna()
            calibration = frame[extra]
            if len(calibration):
                if mode=="frequency":
                    w = calibration.parent.map(counts).fillna(0.) if len(counts) else pd.Series(1.,index=calibration.index)
                elif mode=="scarce":
                    w = (calibration.natural.eq(True)|~calibration.parent.isin(supported)).astype(float)
                else:
                    raise ValueError(mode)
                weight[extra] = w/w.groupby([calibration.day,calibration.member]).transform("sum")
            frame["training_weight"] = weight
            frame = frame[weight>0].copy()
            if len(frame):
                np.testing.assert_allclose(frame.groupby(["day","member"]).training_weight.sum(),1.,atol=1e-12,rtol=0)
            worlds.append((frame,cost[use][weight>0],base[use][weight>0]))
            shares.append(frame[["day","parent","training_weight"]])
        training.append(worlds)
    profile = []
    summed = pd.concat(shares).groupby(["parent","day"]).training_weight.sum().reset_index()
    for parent,g in summed.groupby("parent"):
        mass = g.training_weight.to_numpy()
        profile.append(dict(parent=int(parent),support=parent in supported,frequency=counts.get(parent,0.),
                            dates=len(mass),effective_days=mass.sum()**2/(mass@mass),mass=mass.sum()))
    # Without under-supported plans the second design recovers natural-only rows and weights.
    if mode=="scarce" and len(supported)==11:
        for donors,b in zip(training,banks):
            for (f,cost,_),(original,old,_) in zip(donors,b["natural"]):
                prior = mature(original,cutoff)
                np.testing.assert_array_equal(f[["day","parent"]].fillna(-1).to_numpy(),prior[["day","parent"]].fillna(-1).to_numpy())
                np.testing.assert_array_equal(cost,old[original.day.to_numpy(dtype="datetime64[D]")+1<cutoff])
    return training,supported,profile


def run(root,pilot):
    banks = [aug.bank(root,s) for s in range(10,15)]
    old = part.read(aug.HERE/"decisions.csv")
    profiles,decisions,metrics = [],[],[]
    @lru_cache(None)
    def train(cutoff,mode):
        donors,supported,profile = prepared(banks,cutoff,mode)
        rules,days,_ = aug.table.learn(donors,cutoff,"split")
        profiles.extend(dict(cutoff=str(cutoff),mode=mode,**row) for row in profile)
        return rules,days,supported
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases = part.load(root,seed,stage)
            for world,case in zip(("raw","refit"),cases):
                day,member,masks,paths,off = case
                rr = np.arange(len(day))
                g = frame[frame.world==world].reset_index(drop=True)
                active = rr[g.program.notna().to_numpy()]
                for mode in MODES:
                    labels = np.zeros(len(rr),int)
                    key = dict(seed=seed,stage=stage,world=world)
                    for r in active:
                        date = min(day) if stage=="check" else day[r]
                        cutoff = part.late.gate.monday(np.datetime64(date,"D"))
                        rules,days,support = train(cutoff,mode)
                        p = int(g.parent[r])
                        col,cut,a,b = rules.get(p,(-1,0.,0,0))
                        labels[r] = a if col<0 or g.loc[r,part.FIELDS[col]]<=cut else b
                        decisions.append(dict(**key,method=mode,day=day[r],member=member[r],parent=p,
                                              cutoff=str(cutoff),latest=days[-1] if days else "",natural_support=p in support,
                                              col=col,threshold=cut,left=a,right=b,tail=labels[r]))
                    trace = paths[masks[labels,rr],rr]
                    metrics.extend(part.late.stump.score(trace,off,mode,key))
                    if mode=="frequency":
                        metrics.extend(part.late.stump.shuffle(masks,paths,off,labels,day,active,key))
                if pilot:
                    return
    d = pd.DataFrame(decisions)
    recent = d[d.stage=="check"].query("method=='scarce'")
    cmp = recent.merge(old.query("method=='natural'"),on=["seed","stage","world","day","member"],validate="one_to_one")
    assert cmp.natural_support_x.all()
    if len({z["parent"] for z in profiles if z["cutoff"]==recent.cutoff.iloc[0] and z["support"]})==11:
        np.testing.assert_array_equal(cmp.tail_x,cmp.tail_y)
    for name,data in (("decisions",d),("metrics",pd.DataFrame(metrics)),("weights",pd.DataFrame(profiles))):
        data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
