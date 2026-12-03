"""Share complete causal control programs across paired surrogate trajectories."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e648 import return_flow as prev

policy,first = prev.policy,prev.first
PROGRAMS = ("low_low","low_high","high_low","high_high","mid_low","mid_high","sensor_base",
            "damp_half","damp_full","trim_fixed","trim_endpoint")
EARLY = list(range(6))
MENUS = {"early":EARLY,"damping":[6,7,8],"duration":[6,9,10],"recovery":list(range(6,11)),
         "early_base":list(range(7)),"early_fixed":EARLY+[9],"combined":list(range(11))}


def cell(root,key,calendar,feedback):
    day,member,code,off,_,early = policy.plant.load(root,key,calendar)
    ids = pd.MultiIndex.from_arrays([day,member],names=policy.ID)
    d = feedback.get_group(key).set_index(policy.ID).loc[ids]
    selected = 2*d.parent.to_numpy()+d.bit.to_numpy()
    anchor = early[selected,np.arange(len(day))]
    suffix = Path(f"s{key[0]}")/f"{key[1]}_{key[2]}.npz"
    with np.load(root/prev.PROJECT/suffix) as damp, np.load(root/"e649_ammonia_recovery_duration"/suffix) as trim:
        for f in (damp,trim):
            for k,v in (("day",day),("member",member),("code",code),("parent",d.parent),("bit",d.bit)):
                np.testing.assert_array_equal(f[k],v)
        options = np.concatenate((early,anchor[None],damp["traces"],trim["paths"][:2]))
    fork = np.where(code,17+6*((code-1)//3),120)
    mask = np.arange(120)<fork[:,None]
    for path in options[6:]:
        np.testing.assert_array_equal(path[mask],anchor[mask])
    terms = first.prefix.step.capacity.contributions(options,off)
    same = np.stack([(options==p).all(axis=(2,3)).T for p in early],axis=-1)
    return day,member,options,off,terms,same


def run(root,pilot):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    refs = {k:pd.read_csv(HERE.parent/f"{e}/bounds.csv").query(cond).set_index(policy.KEY)
            for k,e,cond in (("early","e642","first_count==3 and tail=='free'"),
                             ("damping","e648","seed>=10"),("duration","e649","seed>=10"))}
    report,records,metrics = [],[],[]
    for seed in ([13] if pilot else range(10,15)):
        for stage in ("fit","check"):
            cells = {w:cell(root,(seed,stage,w),calendar,feedback) for w in ("raw","refit")}
            d,m = cells["raw"][:2]
            np.testing.assert_array_equal(d,cells["refit"][0])
            np.testing.assert_array_equal(m,cells["refit"][1])
            for scope,worlds in (("raw",["raw"]),("refit",["refit"]),("paired",["raw","refit"])):
                terms = np.concatenate([cells[w][4] for w in worlds],axis=2)
                eq = np.stack([cells[w][5] for w in worlds])
                # Match to any early program in each world or to the same program in both.
                physical_new = ~eq.any(axis=-1).all(axis=0)
                common_new = ~eq.all(axis=0).any(axis=-1)
                assert (physical_new<=common_new).all() and not physical_new[:,:7].any()
                for menu,arms in MENUS.items():
                    tag = dict(seed=seed,stage=stage,scope=scope,menu=menu)
                    penalty = physical_new[:,arms] if menu=="combined" else np.zeros_like(physical_new[:,arms])
                    take,minimum = first.prefix.omissions.solve(terms[:,arms],penalty)
                    ok = take is not None
                    if len(worlds)==1 and menu in refs:
                        assert ok==refs[menu].loc[(seed,stage,scope),"possible"]
                    result = tag|dict(possible=ok,min_physical=minimum if menu=="combined" else None,min_common=None)
                    solutions = {"physical":take}
                    if menu=="combined":
                        penalty2 = common_new[:,arms]
                        if np.array_equal(penalty,penalty2):
                            extra,n = take,minimum
                        else:
                            extra,n = first.prefix.omissions.solve(terms[:,arms],penalty2)
                        assert ok==(extra is not None) and (not ok or minimum<=n)
                        result["min_common"] = n
                        if scope=="paired":
                            solutions["common"] = extra
                    report.append(result)
                    if not ok:
                        continue
                    for objective,solution in solutions.items():
                        choice = np.array(arms)[solution]
                        for day,member,arm in zip(d,m,choice):
                            records.append(tag|dict(objective=objective,day=day,member=member,program=PROGRAMS[arm]))
                        for w in worlds:
                            paths,off = cells[w][2:4]
                            for end in first.ENDS:
                                base = first.costs(off,end).mean(axis=0)
                                diff = first.costs(paths[choice,np.arange(len(d))],end).mean(axis=0)-base
                                saving = -100*diff[0]/base[0]
                                assert saving>=.5-1e-8 and (diff[1:]<=policy.LIMIT[1:]+1e-8).all()
                                metrics.append(tag|dict(objective=objective,world=w,end=end,saving=saving)
                                               |dict(zip(first.FIELDS,diff)))
    table = pd.DataFrame(report)
    wide = table.pivot(index=["seed","stage","scope"],columns="menu",values="possible")
    assert (wide.early<=wide.early_base).all() and (wide.early_base<=wide.combined).all()
    assert (wide.early<=wide.early_fixed).all() and (wide.early_fixed<=wide.combined).all()
    assert (wide.damping<=wide.recovery).all() and (wide.duration<=wide.recovery).all() and (wide.recovery<=wide.combined).all()
    paired = table.pivot(index=["seed","stage","menu"],columns="scope",values="possible")
    paired["free"] = paired.raw & paired.refit
    assert (paired.paired<=paired.free).all()
    per_seed = paired[["free","paired"]].stack().rename("possible").reset_index().pivot(
        index=["seed","menu","scope"],columns="stage",values="possible")
    per_seed["joint"] = per_seed.all(axis=1)
    print(per_seed.groupby(["menu","scope"]).sum())
    if not pilot:
        for name,data in (("bounds",table),("by_seed",per_seed.reset_index()),("witness",records),("metrics",metrics)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
