"""Bound joint period performance after filtering local first actions by water and air."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e580 import planner

grouped=planner.grouped
MODES=("free","water","water_air","greedy")


def allowed_sets(paths,actions,info,endpoint):
    days,_,code,_,state,original,_=info
    menus={k:[] for k in MODES}
    for r in range(len(days)):
        if not state["neighbors"][r]:
            for options in menus.values():
                options.append([int(original[r])])
            continue
        parent=int(state["parent"][r])
        pre=state["at45"][r]%2
        masks=[m for m in range(15) if m%2==pre and (m^parent).bit_count()<=2 and m.bit_count()<=3]
        sets={mode:[pre] for mode in MODES}
        for slot in (1,2,3):
            t=15+6*((code[r]-1)//3)+slot-1
            by_prefix={}
            for prefix in sets["free"]:
                ids=np.array([m for m in masks if m%(1<<slot)==prefix])
                base=planner.tail(actions,r,prefix,slot)
                v,a=[],[]
                for end in ((120,) if endpoint=="overnight" else (95,120)):
                    if t >= end:
                        # The completed endpoint has no remaining action-dependent cost.
                        assert (paths[ids, r, :end] == paths[base, r, :end]).all()
                        v.append(np.zeros(len(ids)))
                        a.append(np.zeros(len(ids)))
                        continue
                    ref=planner.physical(paths[base,r,t:end])
                    costs=planner.control.budget.physical(paths[ids,r,t:end])-ref
                    v.append(np.maximum(0.,((costs[:,1:]-[0.,0.,.05])/[15.,15.,.05]).max(1)))
                    air_change = costs[:, 0]
                    if endpoint == "both":
                        if ref[0] > 0:
                            air_change = 100 * air_change / ref[0]
                        else:
                            assert ref[0] == 0 and (air_change >= 0).all()
                            air_change = np.where(air_change == 0, 0., np.inf)
                    a.append(air_change)
                water=np.max(v,axis=0).round(9)
                air=np.max(a,axis=0).round(8)
                safe=water==water.min()
                cheap=safe & (air==air[safe].min())
                best=min(ids[cheap],key=lambda m:((int(m)^parent).bit_count(),int(m)))
                by_prefix[prefix]={mode:np.unique(np.asarray(chosen)%(2<<slot)).tolist()
                                   for mode,chosen in zip(MODES,(ids,ids[safe],ids[cheap],[best]))}
            sets={mode:sorted({n for pre in prev for n in by_prefix[pre][mode]}) for mode,prev in sets.items()}
        for k,mode in enumerate(MODES):
            assert sets[mode] and (not k or set(sets[mode])<=set(sets[MODES[k-1]]))
            menus[mode].append(sets[mode])
    return menus


def run(root,seed,pilot):
    results,operations,witness=[],[],[]
    ref=pd.read_csv(HERE.parent/"e581"/"metrics.csv").query("seed==@seed and mode=='both'")
    for stage in ("fit","check"):
        for world in planner.pi.WORLDS:
            info=planner.control.dose.program(root,f"s{seed}",stage,world)
            day,member,_,paths,neutral,_=grouped.load_run(root,seed,stage,world)
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                actions=f["actions"]
            costs=[]
            for end in (95,120):
                off=planner.control.budget.physical(neutral[:,:end])
                delta=planner.control.budget.physical(paths[:,:,:end])-off
                delta[:,:,0]*=100/off[:,0].mean()
                costs.append(delta/len(day))
            effects=np.stack(costs,axis=2)
            for endpoint in ("overnight","both"):
                sets=allowed_sets(paths,actions,info,endpoint)
                previous=np.inf
                for mode,menu in sets.items():
                    row=np.repeat(np.arange(len(day)),[len(v) for v in menu])
                    labels=np.concatenate(menu)
                    chosen,val=grouped.bound.optimize(np.arange(len(day)),row,effects[labels,row],False,solver_options=grouped.OPTIONS)
                    assert val<=previous+2e-7
                    previous=val
                    results.append(dict(seed=seed,stage=stage,world=world,scope=endpoint,mode=mode,
                                        water=chosen is not None,half=val>=.5-1e-8,saving=val if chosen is not None else np.nan,
                                        choices=len(labels)))
                    if mode=="greedy" and endpoint=="overnight":
                        known=ref.query("stage==@stage and world==@world").sort_values("end")
                        assert (chosen is not None)==known.water.all()
                        if chosen is not None:
                            np.testing.assert_allclose(val,known.saving.min(),rtol=0,atol=2e-7)
                    if chosen is not None or mode=="greedy":
                        selected=labels[chosen] if chosen is not None else labels
                        trace=paths[selected,np.arange(len(day))]
                        audit=planner.control.budget.measures(trace,neutral,dict(seed=seed,stage=stage,world=world,scope=endpoint,mode=mode))
                        if chosen is not None:
                            assert all(v["water"] for v in audit)
                            np.testing.assert_allclose(min(v["saving"] for v in audit),val,rtol=0,atol=2e-7)
                        if mode=="greedy" and endpoint=="overnight":
                            cols=["air","nh","do","mean_nh","saving"]
                            np.testing.assert_allclose(pd.DataFrame(audit)[cols].to_numpy(),known[cols].to_numpy(),rtol=0,atol=1e-8)
                        operations.extend(audit)
                        witness.extend(dict(seed=seed,stage=stage,world=world,scope=endpoint,mode=mode,day=d,member=m,mask=k)
                                       for d,m,k in zip(day,member,selected))
            if pilot:
                return
    dest=root/"e582_local_constraints"/f"s{seed}"
    dest.mkdir(exist_ok=True,parents=True)
    for name,records in (("bounds",results),("metrics",operations),("witness",witness)):
        pd.DataFrame(records).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("root",type=Path)
    arg.add_argument("--seed",type=int,choices=range(10,15))
    arg.add_argument("--pilot",action="store_true")
    a=arg.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics","witness"):
            pd.concat([pd.read_csv(a.root/"e582_local_constraints"/f"s{i}"/f"{name}.csv") for i in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
