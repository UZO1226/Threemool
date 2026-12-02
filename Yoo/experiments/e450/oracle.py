"""Distinguish immediate water cost errors from errors in tail-state matching."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e449"))
import forecast as policy

stable, direct, planner = policy.stable, policy.direct, policy.planner
PROJECT = "e450_one_step_oracle_inputs"
MODES = ("forecast","neighbors","immediate","both")


def run(root, seed, smoke):
    banks = [policy.build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    original = root/policy.PROJECT/f"s{seed}"
    water = pd.read_csv(original/"water.csv",float_precision="round_trip").set_index(["stage","world","day","member","bit"]).sort_index()
    metrics, contrasts, decisions = [], [], []
    for stage in stable.STAGES:
        for world in stable.WORLDS:
            case = planner.prior.load(root,seed,stage,world)
            cell = stable.load(root,seed,stage,world)
            dates = cell.day.astype("datetime64[D]")
            blocked = np.unique(np.r_[dates-1,dates,dates+1])
            eligible = {d:[np.flatnonzero((b.day+1<d)&~np.isin(b.day,blocked)) for b in banks] for d in np.unique(dates)}
            tags = dict(seed=seed,stage=stage,world=world)
            ids = {mode:np.zeros(len(dates),int) for mode in MODES}
            for r in np.flatnonzero(case.code):
                step = 14+6*((case.code[r]-1)//3)
                values = water.loc[(stage,world,cell.day[r],cell.member[r])].sort_index()
                np.testing.assert_array_equal(values.index,[0,1])
                assert (values.step==step).all()
                pred = values[["projected_nh","projected_do"]].to_numpy()
                real = np.stack([case.paths[bit,r,step,1:] for bit in range(2)])
                np.testing.assert_array_equal(real,values[["realized_nh","realized_do"]].to_numpy())
                flow = case.actions[0,r,:2]
                np.testing.assert_array_equal(flow,values.flow.to_numpy())
                diff, target = pred[1]-pred[0],real[1]-real[0]
                contrasts.append(dict(**tags, day=cell.day[r], member=cell.member[r], distinct=flow[0]!=flow[1],
                                      pred_nh=diff[0], true_nh=target[0], pred_do=diff[1], true_do=target[1]))
                x = cell.inputs[r]
                for mode in MODES:
                    query_water = real if mode in ("neighbors","both") else pred
                    cost_water = real if mode in ("immediate","both") else pred
                    query = np.column_stack((np.broadcast_to(x,(2,6)),[step,step],flow,query_water-x[3:5]))
                    ids[mode][r],_ = policy.select(banks,eligible[dates[r]],query,policy.immediate(flow,cost_water),"projected")
            with np.load(original/f"{stage}_{world}_projected.npz") as old:
                np.testing.assert_array_equal(old["mask"],ids["forecast"])
                np.testing.assert_array_equal(old["trace"],case.paths[ids["forecast"],np.arange(len(dates))])
            for mode,masks in ids.items():
                indices = np.searchsorted(stable.MASKS,masks)
                delta = cell.delta[np.arange(len(dates)),indices].mean(0)
                paths = case.paths[masks,np.arange(len(dates))]
                changed = (paths!=case.paths[ids["forecast"],np.arange(len(dates))]).any(axis=(1,2)).sum()
                for j,end in enumerate(stable.CONDITIONS):
                    d = delta[j]
                    pct = -100*d[0]/cell.air_base[j]
                    safe = (d[1:]<=stable.LIMIT[1:]+1e-9).all()
                    metrics.append(dict(**tags,mode=mode,endpoint=end,saving_pct=pct,safe=safe,half=safe and pct>=.5-1e-9,
                                        changed_paths=changed,**dict(zip(direct.MEASURES,d))))
                decisions.extend(dict(**tags,day=day,member=member,mode=mode,mask=mask)
                                 for day,member,mask in zip(cell.day,cell.member,masks))
            if smoke:
                print(seed,stage,world,"verified reproduced original choices and two oracle substitutions",flush=True)
                return
        print(seed,stage,"complete",flush=True)
    for name,data in (("metrics",metrics),("contrasts",contrasts),("choices",decisions)):
        pd.DataFrame(data).to_csv(dest/f"{name}.csv",index=False)


def collect(root):
    for name in ("metrics","contrasts","choices"):
        d=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
        if name=="metrics":
            d.to_csv(HERE/"metrics.csv",index=False)
            d.query("endpoint in ['day','carry']").groupby(["seed","mode","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
        if name=="contrasts":
            for field in ("nh","do"):
                d[f"error_{field}"]=(d[f"pred_{field}"]-d[f"true_{field}"]).abs()
                d[f"zero_{field}"]=d[f"true_{field}"].abs()
            d["paths"]=1
            d.groupby(["seed","stage","world","distinct"]).agg({"paths":"sum","error_nh":"mean","zero_nh":"mean",
                                                                "error_do":"mean","zero_do":"mean"}).to_csv(HERE/"paired_response.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        run(a.root,a.seed,a.smoke)
