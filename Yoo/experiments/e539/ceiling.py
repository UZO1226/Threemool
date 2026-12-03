"""Compute directional command bounds with the downstream sensor policy actually executed."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e536.verify_signals import allowed_action
from e537 import selection

bound = selection.bound
PROJECT = "e539_directional_command_bounds"
FLAGS = list(product(("keep", "low", "high"), repeat=2))


def branches(case, original, forced, rules):
    days, members, codes, _, _, paths, _ = case
    arms = np.tile(original, (len(FLAGS), 1))
    for row, (day, member, code) in enumerate(zip(days,members,codes)):
        if not code:
            assert np.all(paths[original[row],row] == paths[forced[row],row])
            continue
        d = rules.loc[day,member]
        if not d.neighbors:
            assert original[row] == forced[row] == d.original
            continue
        parent = int(d.parent)
        t = int(d.step)
        first = int(d.at45) % 4
        for i, flags in enumerate(FLAGS):
            prefix = first
            for slot, flag, rule in zip((2,3), flags, (d.rule60,d.rule75)):
                k = t+slot-2
                a, h, o = paths[prefix,row,k-1:k+1].T
                h, o = h.astype(np.float32).astype(float), o.astype(np.float32).astype(float)
                state = h[1]-h[0], o[0]-o[1], a[0]-a[1]
                selected = int(rule) if flag=="keep" else int(flag=="high")
                previous = prefix
                prefix = allowed_action(selected,state,parent,prefix,slot)
                np.testing.assert_array_equal(paths[previous,row,:k+1],paths[prefix,row,:k+1])
            arms[i,row] = prefix
    np.testing.assert_array_equal(arms[FLAGS.index(("keep","keep"))], original)
    np.testing.assert_array_equal(arms[FLAGS.index(("low","low"))], forced)
    return arms


def details(case, masks):
    measure = bound.edit.info.assign.raw.measures
    paths = case[5][masks,np.arange(len(masks))]
    off = case[6]
    day, total = [(measure(paths[:,:end])-measure(off[:,:end])).mean(0) for end in (95,120)]
    late = (measure(paths[:,95:])-measure(off[:,95:])).mean(0)
    np.testing.assert_allclose(day[:3]+late[:3],total[:3],atol=1e-8,rtol=0)
    return dict(pct_day=-100*day[0]/measure(off[:,:95])[:,0].mean(),
                pct_total=-100*total[0]/measure(off)[:,0].mean(), nh_total=total[1],
                do_day=day[2],do_overnight=late[2],do_total=total[2],mean_nh=total[3])


def run(root,seed):
    folder=f"s{seed}"
    source=root/"e536_direct_sensor_plans"/folder
    low=root/"e538_late_oxygen_limit"/folder
    log=pd.read_csv(source/"decisions.csv").query("method=='all'")
    baseline=pd.read_csv(source/"metrics.csv").query("method=='all'")
    records,witness,physical,individual=[],[],[],[]
    menus={"hold":[("keep","keep")],"at60":[("keep","keep"),("low","keep")],
           "at75":[("keep","keep"),("keep","low")],"down":list(product(("keep","low"),repeat=2)),
           "both":FLAGS}
    for stage in ("fit","check"):
        cases, arms=[],[]
        for world in bound.edit.WORLDS:
            case=bound.edit.info.read(root,seed,stage,world,masks=np.arange(16))
            name=f"{stage}_{world}"
            actual=selection.stages.read(source,name,"all",case)
            forced=selection.stages.read(low,name,"low",case)
            d=log.query("stage==@stage and world==@world").set_index(["day","member"])
            arms.append(branches(case,actual,forced,d))
            cases.append(case)
            physical.append(dict(seed=seed,stage=stage,world=world,mode="hold",shared=True,**details(case,actual)))
        for k in range(3):
            np.testing.assert_array_equal(cases[0][k],cases[1][k])
        vals={}
        for mode,options in menus.items():
            for shared in (True,False):
                ids=[FLAGS.index(opt) for opt in options]
                value, masks=selection.evaluate(cases,arms,ids,shared)
                vals[mode,shared]=value
                key=dict(seed=seed,stage=stage,mode=mode,shared=shared)
                records.append(dict(**key,water=masks is not None,saving=value if masks is not None else np.nan,
                                    half=value>=.5-1e-8))
                if mode=="hold":
                    prev=baseline.query("stage==@stage")
                    assert prev.safe.all()==(masks is not None)
                    if masks is not None:
                        np.testing.assert_allclose(value,prev.saving_pct.min(),atol=2e-7,rtol=0)
                elif masks is not None:
                    for w,world in enumerate(bound.edit.WORLDS):
                        physical.append(dict(**key,world=world,**details(cases[w],masks[:,w])))
                    witness.extend(dict(**key,day=d,member=j,raw=a,refit=b)
                                   for d,j,(a,b) in zip(*cases[0][:2],masks))
            assert vals[mode,True]<=vals[mode,False]+2e-7
            separate = []
            for w,world in enumerate(bound.edit.WORLDS):
                case = cases[w]
                menus_by_row = [np.unique(m) for m in arms[w][ids].T]
                row = np.repeat(np.arange(len(case[0])), [len(m) for m in menus_by_row])
                labels = np.concatenate(menus_by_row)
                pick, value = bound.optimize(case[0],row,case[4][row,labels],False,solver_options=selection.schedule.OPTIONS)
                separate.append(value)
                report = dict(seed=seed,stage=stage,world=world,mode=mode,water=pick is not None)
                if pick is not None:
                    data = details(case,labels[pick])
                    assert max(data["do_day"],data["do_total"],data["nh_total"])<=1e-8 and data["mean_nh"]<=.05+1e-8
                    np.testing.assert_allclose(min(data["pct_day"],data["pct_total"]),value,atol=2e-7,rtol=0)
                    report.update(data)
                individual.append(report)
            assert np.isfinite(min(separate)) == np.isfinite(vals[mode,False])
            if np.isfinite(min(separate)):
                np.testing.assert_allclose(min(separate),vals[mode,False],rtol=0,atol=2e-7)
        for shared in (True,False):
            for m in ("at60","at75"):
                assert vals["hold",shared]<=vals[m,shared]+2e-7 and vals[m,shared]<=vals["down",shared]+2e-7
            assert vals["down",shared]<=vals["both",shared]+2e-7
    dst=root/PROJECT/folder
    dst.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(records).to_csv(dst/"bounds.csv",index=False)
    pd.DataFrame(individual).to_csv(dst/"individual.csv",index=False)
    pd.DataFrame(physical).to_csv(dst/"physical.csv",index=False)
    pd.DataFrame(witness,columns=["seed","stage","mode","shared","day","member","raw","refit"]).to_csv(dst/"witness.csv",index=False)
    print(seed,"two reference controllers, causal branch prefixes, directional bounds and water integrals verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    if args.seed is None:
        for name in ("bounds","physical","witness","individual"):
            d=pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.pivot(index=["seed","mode","shared"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
    else:
        run(args.root,args.seed)
