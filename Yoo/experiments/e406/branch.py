"""Rebranch the remaining hour after two delivered cut-only transitions."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e403"))
import direction as model

capacity = model.capacity
PROJECT = "e406_two_step_branch"


def run(root,seed):
    study = model.pi.HistoricalStudy(seed,root/PROJECT)
    for stage,world in product(("fit","check"),model.pi.WORLDS):
        dest = study.out/stage/world/"branches.npz"
        if dest.exists():
            continue
        day,member,codes,arms = model.mag.observed.directions.load(root,seed,stage,world)
        start = np.where(codes,6*((codes-1)//3)+12,120)
        before = np.arange(120)<start[:,None]+2
        with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as f:
            old = f["paths"]
            for field,expected in (("day",day),("member",member),("code",codes)):
                np.testing.assert_array_equal(f[field],expected)
        paths = []
        for arm in model.mag.IDS:
            if arm==model.controller.CUT:
                trace = arms["cut"]
            else:
                def switch(t,obs,log,base,goal,candidate,accepted):
                    mode = np.where(t<start+2,model.controller.CUT,arm)
                    take = (((mode&1)>0)&(candidate<base)) | (((mode&2)>0)&(candidate>base))
                    return (start<=t)&(t<start+6)&take
                trace,_ = model.pi.simulate(study,world,study.dates[stage],codes,"both",
                                            initial_pulse=False,recovery_switch=switch)
            np.testing.assert_array_equal(trace[before],arms["cut"][before])
            equal = np.all(~before|(arms["cut"][:,:,0]==old[arm,:,:,0]),axis=1)
            np.testing.assert_array_equal(trace[equal],old[arm,equal])
            paths.append(trace)
        dest.parent.mkdir(parents=True,exist_ok=True)
        model.pi.publish(dest,day=day,member=member,code=codes,paths=np.stack(paths))
        print(seed,stage,world,"verified",flush=True)


def summarize(root):
    expected = pd.read_csv(HERE.parent/"e405/cases.csv").query("policy=='cut' and extra==1").set_index(["seed","stage","world"])
    records,metrics,witness,opportunities = [],[],[],[]
    for seed,stage in product(range(10,15),("fit","check")):
        cells = {}
        for world in model.pi.WORLDS:
            day,member,codes,arms = model.mag.observed.directions.load(root,seed,stage,world)
            with np.load(root/PROJECT/f"s{seed}"/stage/world/"branches.npz") as f:
                paths = f["paths"]
                for k,v in (("day",day),("member",member),("code",codes)):
                    np.testing.assert_array_equal(f[k],v)
            cells[world] = (day,member,paths,arms["off"],capacity.contributions(paths,arms["off"]))
            with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as f:
                old = f["paths"][model.mag.IDS]
            starts = np.where(codes,6*((codes-1)//3)+12,120)
            committed = np.arange(120)<starts[:,None]+2
            compatible = np.all((old[:,:,:,0]==paths[0,:,:,0])|~committed,axis=2)
            assert np.all(compatible[0])
            old_movable = (compatible & np.any(old!=paths[:1],axis=(2,3))).any(axis=0)
            new_movable = np.any(paths!=paths[:1],axis=(0,2,3))
            assert np.all(~old_movable|new_movable)
            assert old_movable.sum()==expected.loc[seed,stage,world].distinct_future
            new_path = np.zeros(len(day),bool)
            for candidate in paths:
                matches = compatible & np.all(old==candidate,axis=(2,3))
                new_path |= ~matches.any(axis=0)
            assert not new_path[codes==0].any()
            opportunities.append(dict(seed=seed,stage=stage,world=world,active=int((codes>0).sum()),
                                      old_movable=int(old_movable.sum()),new_movable=int(new_movable.sum()),
                                      newly_distinct=int(new_path.sum())))
        shared_rows = []
        for group,subset in (("paired",cells),*((w,{w:data}) for w,data in cells.items())):
            b,win,met,mins = [],[],[],[]
            capacity.evaluate(subset,"paired_member",dict(seed=seed,stage=stage,group=group),(b,win,met,mins))
            result = b[0]
            records.append(result)
            for row in win:
                row["permission"] = model.mag.MENU[row["action"]]
            witness.extend(win)
            metrics.extend(met)
            if group=="paired":
                shared = result
            else:
                previous = expected.loc[seed,stage,group]
                if pd.notna(previous.worst_pct):
                    assert result["feasible"] and result["exact"]>=previous.worst_pct-1e-7
                if shared["feasible"]:
                    assert result["feasible"] and result["exact"]>=shared["exact"]-1e-7
                shared_rows.append(result)
        feasible = all(r["feasible"] for r in shared_rows)
        minimum = min(r["exact"] for r in shared_rows) if feasible else None
        records.append(dict(seed=seed,stage=stage,group="free",feasible=feasible,exact=minimum,
                            half=minimum is not None and minimum>=.5-1e-8))
    df = pd.DataFrame(records)
    df.groupby(["group","seed"]).half.all().to_csv(HERE/"by_seed.csv")
    for name,table in (("bounds",df),("metrics",metrics),("witness",witness),("opportunities",opportunities)):
        pd.DataFrame(table).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    arg=p.parse_args()
    if arg.seed is None:
        summarize(arg.root)
    else:
        run(arg.root,arg.seed)
