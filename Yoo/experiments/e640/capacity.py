"""Enumerate fixed guarded feedback policies with concentrations and delivery gaps."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e633 import scores
from e625 import first

joint = scores.joint
FIELDS = [*joint.FIELDS, "gap", "nh_level", "do_level"]
SIZES = (8,10,14,18)


def features(root, bank):
    gap = scores.features(bank,root)["gap"]
    levels = [np.zeros((*x.shape[:2],2)) for x in gap.features]
    for (seed,stage,world),idx in bank.frame.groupby(joint.KEY).indices.items():
        with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as source:
            tr = source["original"]
        rr = np.arange(len(idx))[:,None]
        for j in range(3):
            t = bank.frame.start.to_numpy()[idx,None]+j
            parents = bank.nodes[j][idx]
            last = tr[parents,rr,np.maximum(0,t-1),1:]
            live = bank.available[j][idx]
            for side in (0,1):
                child = bank.nodes[j+1][idx,side::2]
                at_child = tr[child,rr,np.maximum(0,t-1),1:]
                np.testing.assert_array_equal(last[live],at_child[live])
            levels[j][idx] = last
    return [np.concatenate((x,y),axis=2) for x,y in zip(gap.features,levels)]


def options(bank, data):
    days = pd.to_datetime(bank.frame.day)
    cutoff = days[bank.frame.stage=="check"].min()
    cutoff -= pd.Timedelta(days=cutoff.weekday())
    past = (bank.frame.stage=="fit") & (days+pd.Timedelta(days=1)<cutoff)
    output, records = [], []
    for j,x in enumerate(data):
        mask = past.to_numpy()[:,None] & bank.available[j] & bank.distinct[j]
        values = np.median(x[mask],axis=0)
        seq = [joint.Rule(),joint.Rule(above=True)]
        splits = [*enumerate(values),(4,4.),(5,2.)]
        seq.extend(joint.Rule(f,v,above) for f,v in splits for above in (False,True))
        output.append(seq)
        for i,r in enumerate(seq):
            records.append(dict(slot=45+15*j,option=i,field="constant" if r.field<0 else FIELDS[r.field],
                           threshold=r.value,above=r.above,observations=mask.sum(),cutoff=str(cutoff.date())))
    return output,records


def evaluate(root,pilot):
    bank = joint.load(root)
    reverse,_ = scores.direction.orientations(bank,root)
    data = features(root,bank)
    rules, thresholds = options(bank,data)
    choices = np.asarray(list(product(range(18),repeat=3)))
    a,b,c = choices.T
    outcomes, physical = {}, []
    for key,idx in bank.frame.groupby(joint.KEY).indices.items():
        seed,stage,world = key
        if pilot and seed!=11:
            continue
        rr = np.arange(len(idx))
        leaf = np.zeros((len(choices),len(idx)),int)
        for j,branch in enumerate((a,b,c)):
            live = bank.available[j][idx]
            actions = np.stack([live & r.evaluate(data[j][idx]) for r in rules[j]])
            signed = actions ^ reverse[j][idx]
            leaf = 2*leaf + signed[branch[:,None],rr,leaf]
        ranks = bank.nodes[3][idx][rr,leaf]
        total = bank.delta[idx][rr,ranks].mean(axis=1)
        total[...,0] *= 100/bank.base[idx,:,0].mean(axis=0)
        v = ((total-joint.LIMIT)/joint.SCALE).max(axis=(1,2))
        passed = ((total-joint.LIMIT)<=1e-9).all(axis=(1,2))
        outcomes[key] = v,passed,total
        for size in SIZES:
            inside = (choices<size).all(axis=1)
            ids = np.flatnonzero(inside)
            best = ids[v[ids].argmin()]
            row = dict(zip(joint.KEY,key))|dict(width=size,passing=passed[ids].sum(),min_violation=v[best],
                a=a[best],b=b[best],c=c[best],day_air_upper=-total[ids,0,0].min(),morning_air_upper=-total[ids,1,0].min())
            for j,label in enumerate(("day","morning")):
                for k,f in enumerate(first.FIELDS):
                    row[label+"_"+f] = total[best,j,k]
            physical.append(row)
    history = pd.read_csv(HERE.parent/"e633/ceiling.csv",dtype={"fit":str,"check":str},keep_default_na=False)
    all_cells, feasible, common = [], [], []
    for seed in ([11] if pilot else range(10,15)):
        pass_stage = {}
        for stage in ("fit","check"):
            v = np.maximum(outcomes[seed,stage,"raw"][0],outcomes[seed,stage,"refit"][0])
            ok = outcomes[seed,stage,"raw"][1] & outcomes[seed,stage,"refit"][1]
            pass_stage[stage] = ok
            for size in SIZES:
                ids = np.flatnonzero((choices<size).all(axis=1))
                best = ids[v[ids].argmin()]
                all_cells.append(dict(seed=seed,stage=stage,width=size,policies=len(ids),passing=ok[ids].sum(),
                                      min_violation=v[best],a=a[best],b=b[best],c=c[best]))
                for world in ("raw","refit"):
                    chosen = outcomes[seed,stage,world][2][best]
                    for j,end in enumerate(joint.ENDS):
                        common.append(dict(seed=seed,stage=stage,world=world,width=size,end=end,
                                           a=a[best],b=b[best],c=c[best],saving=-chosen[j,0],
                                           nh=chosen[j,1],do=chosen[j,2],mean_nh=chosen[j,3]))
                if size in (8,10):
                    old = history[history["mode"]==("sensors" if size==8 else "gap")].sort_values(["a","b","c"])
                    np.testing.assert_array_equal(choices[ids],old[["a","b","c"]])
                    np.testing.assert_array_equal(ok[ids],[str(seed) in value.split("|") for value in old[stage]])
        for size in SIZES:
            mask = (choices<size).all(axis=1)
            f,ch = pass_stage["fit"] & mask, pass_stage["check"] & mask
            feasible.append(dict(seed=seed,width=size,fit=f.any(),check=ch.any(),different=f.any() and ch.any(),
                                 same_count=(f&ch).sum()))
    result = pd.DataFrame(feasible)
    print(result.groupby("width")[["fit","check","different","same_count"]].sum())
    if not pilot:
        for name,records in (("seeds",result),("capacity",all_cells),("cells",physical),("thresholds",thresholds),("best_common",common)):
            pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    evaluate(args.root,args.pilot)
