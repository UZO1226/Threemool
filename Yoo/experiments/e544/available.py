"""Test delivered corrections previously excluded by the frozen 45-minute direction."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e543 import first_dose as first

PROJECT = "e544_available_correction"
bound = first.bound


def add_direction(root, study, seed, stage, world):
    case, arms, _ = first.world_data(root,study,seed,stage,world)
    folder = f"s{seed}"
    day,member,code,_,state,original,baseline = first.dose.program(root,folder,stage,world)
    start = np.where(code,12+6*((code-1)//3),120)
    with np.load(root/"e541_feedback_magnitude"/folder/f"{stage}_{world}_full.npz") as f:
        for key,values in (("day",day),("member",member),("code",code),("mask",original)):
            np.testing.assert_array_equal(f[key],values)
        audit = f["audit"]
    rows = np.flatnonzero(state["neighbors"] > 0)
    k = start[rows]+3
    base,target,candidate = audit[rows,k].T
    desired = first.pi.limits(base,target,"both")
    usable = first.pi.inside(candidate-base,desired-base)
    bit = (state["at45"][rows] >> 1) & 1
    signed = (candidate > base).astype(int)
    parent = state["parent"][rows]
    prefix = state["at45"][rows]%2
    available = np.asarray([first.dose.allowed_action(int(s),(),int(p),int(m),1) >> 1
                            for s,p,m in zip(signed,parent,prefix)])
    selected = usable & (bit != signed) & (available == signed)
    changed = rows[selected]
    desired_supply = np.where(selected,candidate,baseline[rows,k,0])
    np.testing.assert_array_equal(baseline[changed,start[changed]+3,0],base[selected])
    state["at45"][changed] ^= 2
    masks = first.forced_masks(state,original)
    with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
        for key,values in (("day",day),("member",member),("code",code)):
            np.testing.assert_array_equal(f[key],values)
        paths = f["paths"][masks,np.arange(len(day))]
    unchanged = np.ones(len(day),bool)
    unchanged[changed] = False
    before = np.arange(120)[None,:] < start[:,None]+3
    for i,tr in enumerate(paths):
        np.testing.assert_array_equal(tr[before],baseline[before])
        np.testing.assert_array_equal(tr[unchanged],case[5][i,unchanged])
        np.testing.assert_array_equal(tr[rows,k,0],desired_supply)
    extra = first.map_rules(paths,masks,start,state)
    route = paths[extra[0],np.arange(len(day))]
    metric = dict(seed=seed,stage=stage,world=world,supported=len(rows),
                  new_raise=int((candidate[selected]>base[selected]).sum()),new_cut=int((candidate[selected]<base[selected]).sum()))
    live,costs = [],[]
    for end in (95,120):
        off = first.measure(case[6][:,:end])
        delta = first.measure(route[:,:end])-off
        avg = delta.mean(0)
        pct = -100*avg[0]/off[:,0].mean()
        water = (avg[1:] <= np.array([0.,0.,.05])+1e-9).all()
        live.append(dict(**metric,end=end,saving=pct,nh=avg[1],do=avg[2],mean_nh=avg[3],water=water,half=water and pct>=.5-1e-9))
        delta = np.stack([first.measure(tr[:,:end])-off for tr in paths],axis=1)
        delta[:,:,0] *= 100/off[:,0].mean()
        costs.append(delta/len(day))
    offset = len(case[5])
    case[4] = np.concatenate((case[4],np.stack(costs,axis=2)),axis=1)
    case[5] = np.concatenate((case[5],paths))
    # Map equivalent new trajectories to the first physical route for this row.
    canon = np.tile(np.arange(offset,offset+4)[:,None],(1,len(day)))
    for j in range(4):
        for i in range(offset+j):
            same = np.all(case[5][i] == paths[j],axis=(1,2))
            canon[j,same] = np.minimum(canon[j,same],i)
    return case,np.vstack((arms,canon[extra,np.arange(len(day))])),live


def run(root,seed):
    study = first.pi.HistoricalStudy(seed,root/first.PROJECT)
    dst = root/PROJECT/f"s{seed}"
    dst.mkdir(parents=True,exist_ok=True)
    width = len(first.ceiling.FLAGS)
    old = pd.read_csv(HERE.parent/"e543"/"bounds.csv").query("seed==@seed and mode=='combined'").set_index(["stage","shared"])
    bounds,live,individual,witness = [],[],[],[]
    for stage in ("fit","check"):
        cases,arms = [],[]
        for world in bound.edit.WORLDS:
            case,options,metrics = add_direction(root,study,seed,stage,world)
            cases.append(case)
            arms.append(options)
            live.extend(metrics)
        for a,b in zip(cases[0][:3],cases[1][:3]):
            np.testing.assert_array_equal(a,b)
        previous = {}
        for mode,ids in (("base",range(3*width)),("added",range(4*width)),
                         ("sensor_suffix",range(0,4*width,width))):
            value,common = first.space.selection.evaluate(cases,arms,ids,True)
            singles = [first.space.independent(c,a,ids) for c,a in zip(cases,arms)]
            separate = min(v for v,_ in singles)
            assert value <= separate+2e-7
            for world,c,(v,r) in zip(bound.edit.WORLDS,cases,singles):
                rec = dict(seed=seed,stage=stage,mode=mode,world=world,water=r is not None)
                if r is not None:
                    rec.update(first.ceiling.details(c,r))
                    np.testing.assert_allclose(v,min(rec["pct_day"],rec["pct_total"]),rtol=0,atol=2e-7)
                individual.append(rec)
            separate_route = np.stack([r for _,r in singles],axis=1) if np.isfinite(separate) else None
            for shared,v,route in ((True,value,common),(False,separate,separate_route)):
                key = dict(seed=seed,stage=stage,mode=mode,shared=shared)
                bounds.append(dict(**key,water=route is not None,saving=v if np.isfinite(v) else np.nan,half=v>=.5-1e-8))
                if route is not None:
                    np.testing.assert_allclose(bound.audit([(c,) for c in cases],route,False),v,rtol=0,atol=2e-7)
                    witness.extend(dict(**key,day=d,member=m,raw=a,refit=b)
                                   for d,m,(a,b) in zip(*cases[0][:2],route))
                if mode == "base":
                    ref = old.loc[stage,shared]
                    assert np.isfinite(v) == ref.water
                    if ref.water:
                        np.testing.assert_allclose(v,ref.saving,rtol=0,atol=2e-7)
                    previous[shared] = v
                elif mode == "added":
                    assert previous[shared] <= v+2e-7
                    previous[shared] = v
                else:
                    assert v <= previous[shared]+2e-7
    for name,records in (("bounds",bounds),("live",live),("individual",individual),("witness",witness)):
        pd.DataFrame(records).to_csv(dst/f"{name}.csv",index=False)
    print(seed,"first delivered flow, reached sensor states, bounds and witnesses verified",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","live","individual","witness"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name == "bounds":
                d.pivot(index=["seed","mode","shared"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
