"""Compare guarded amplitude rollouts with the original feasible two-command directions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e539 import ceiling

selection=ceiling.selection
bound=selection.bound
PROJECT="e542_magnitude_direction_bounds"
EXTRA=("half_cut","half_raise","half_both")


def load_world(root, seed, stage, world, rules):
    folder=f"s{seed}"
    case=list(bound.edit.info.read(root,seed,stage,world,masks=np.arange(16)))
    day,member,code=case[:3]
    tr=case[5]
    name=f"{stage}_{world}"
    live=root/"e541_feedback_magnitude"/folder
    base=selection.stages.read(live,name,"full",case)
    low=selection.stages.read(root/"e538_late_oxygen_limit"/folder,name,"low",case)
    arms=ceiling.branches(case,base,low,rules)
    extra_paths,extra_costs,indices=[],[],[]
    time=np.arange(120)[None,:]
    before=time<np.where(code,15+6*((code-1)//3),120)[:,None]
    measure=bound.edit.info.assign.raw.measures
    rows=np.arange(len(day))
    for i,method in enumerate(EXTRA):
        with np.load(live/f"{name}_{method}.npz") as f:
            for k,v in (("day",day),("member",member),("code",code)):
                np.testing.assert_array_equal(f[k],v)
            path=f["trace"]
        np.testing.assert_array_equal(path[before],tr[base,rows][before])
        previous=np.full(len(day),16+i,int)
        for r in rows:
            for j in np.unique(np.r_[arms[:,r], [v[r] for v in indices]]).astype(int):
                old=tr[j,r] if j<16 else extra_paths[j-16][r]
                if np.array_equal(old,path[r]):
                    previous[r]=j
                    break
        parts=[]
        for end in (95,120):
            off=measure(case[6][:,:end])
            costs=measure(path[:,:end])-off
            costs[:,0]*=100/off[:,0].mean()
            parts.append(costs/len(rows))
        extra_costs.append(np.stack(parts,axis=1))
        extra_paths.append(path)
        indices.append(previous)
    case[4]=np.concatenate((case[4],np.stack(extra_costs,axis=1)),axis=1)
    case[5]=np.concatenate((tr,np.stack(extra_paths)),axis=0)
    return case,np.vstack((arms,indices))


def independent(case, arms, ids):
    menus=[np.unique(v) for v in arms[ids].T]
    row=np.repeat(np.arange(len(menus)),list(map(len,menus)))
    m=np.concatenate(menus)
    choose,value=bound.optimize(case[0],row,case[4][row,m],False,solver_options=selection.schedule.OPTIONS)
    return value,m[choose] if choose is not None else None


def run(root,seed):
    labels=len(ceiling.FLAGS)
    keep=ceiling.FLAGS.index(("keep","keep"))
    groups={"magnitude":[keep,*range(labels,labels+3)],"direction":list(range(labels)),
            "combined":list(range(labels+3))}
    metrics=pd.read_csv(root/"e541_feedback_magnitude"/f"s{seed}"/"metrics.csv")
    source=pd.read_csv(root/"e536_direct_sensor_plans"/f"s{seed}"/"decisions.csv").query("method=='all'")
    old=pd.read_csv(HERE.parent/"e539"/"bounds.csv").query("mode=='both' and seed==@seed").set_index(["stage","shared"])
    bounds,witness,individual=[],[],[]
    for stage in ("fit","check"):
        cases,arms=[],[]
        for world in bound.edit.WORLDS:
            rules=source.query("stage==@stage and world==@world").set_index(["day","member"])
            case,arm=load_world(root,seed,stage,world,rules)
            for method,i in zip(("full",*EXTRA),groups["magnitude"]):
                raw=ceiling.details(case,arm[i])
                ref=metrics.query("method==@method and world==@world and stage==@stage").set_index("end")
                np.testing.assert_allclose([raw["pct_day"],raw["pct_total"],raw["do_total"],raw["nh_total"],raw["mean_nh"]],
                    [ref.loc[95,"saving_pct"],ref.loc[120,"saving_pct"],*ref.loc[120,["do","nh","mean_nh"]]],rtol=0,atol=1e-8)
            cases.append(case)
            arms.append(arm)
        for k in range(3):
            np.testing.assert_array_equal(cases[0][k],cases[1][k])
        values={}
        for mode,ids in groups.items():
            shared, common=selection.evaluate(cases,arms,ids,True)
            singles,chosen=[],[]
            for w,world in enumerate(bound.edit.WORLDS):
                value,route=independent(cases[w],arms[w],ids)
                singles.append(value)
                chosen.append(route)
                rec=dict(seed=seed,stage=stage,mode=mode,world=world,water=route is not None)
                if route is not None:
                    d=ceiling.details(cases[w],route)
                    np.testing.assert_allclose(min(d["pct_day"],d["pct_total"]),value,atol=2e-7,rtol=0)
                    rec.update(d)
                individual.append(rec)
            separate=min(singles)
            assert shared<=separate+2e-7
            for common_choice,v,route in ((True,shared,common),(False,separate,
                                           np.stack(chosen,axis=1) if np.isfinite(separate) else None)):
                key=dict(seed=seed,stage=stage,mode=mode,shared=common_choice)
                values[mode,common_choice]=v
                bounds.append(dict(**key,water=route is not None,saving=v if route is not None else np.nan,half=v>=.5-1e-8))
                if route is not None:
                    np.testing.assert_allclose(bound.audit([(c,) for c in cases],route,False),v,atol=2e-7,rtol=0)
                    witness.extend(dict(**key,day=d,member=j,raw=a,refit=b) for d,j,(a,b) in zip(*cases[0][:2],route))
                if mode=="direction":
                    ref=old.loc[stage,common_choice]
                    assert np.isfinite(v)==ref.water
                    if ref.water:
                        np.testing.assert_allclose(v,ref.saving,atol=2e-7,rtol=0)
                if mode=="combined":
                    assert v+2e-7>=max(values[m,common_choice] for m in ("direction","magnitude"))
    dst=root/PROJECT/f"s{seed}"
    dst.mkdir(exist_ok=True,parents=True)
    for name,data in (("bounds",bounds),("individual",individual),("witness",witness)):
        pd.DataFrame(data).to_csv(dst/f"{name}.csv",index=False)
    print(seed,"all four magnitudes, direction-only bounds and joint witnesses verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is None:
        for name in ("bounds","witness","individual"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.pivot(index=["seed","mode","shared"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
    else:
        run(a.root,a.seed)
