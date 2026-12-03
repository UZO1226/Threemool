"""Factor the contribution of late airflow and water outcomes to guarded program selection."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e580 import planner

MODES=("short","air","water","both")


def rank(cost,masks,parent):
    violation=np.maximum(0.,((cost[:,1:]-[0.,0.,.05])/[15.,15.,.05]).max(1))
    distance=[(int(m)^int(parent)).bit_count() for m in masks]
    return masks[np.lexsort((masks,distance,cost[:,0].round(8),violation.round(9)))[0]]


def alternatives(paths,actions,r,j,prefix,parent,t):
    ids=np.array([m for m in range(15) if m%(1<<j)==prefix and
                  (m^int(parent)).bit_count()<=2 and m.bit_count()<=3])
    base=planner.tail(actions,r,prefix,j)
    all_paths=paths[np.r_[ids,base],r]
    def difference(lo,hi):
        out=planner.control.budget.physical(all_paths[:,lo:hi])
        return out[:-1]-out[-1]
    short=difference(t,t+12)
    late=difference(t+12,120)
    full=difference(t,120)
    np.testing.assert_allclose(full[:,:3],short[:,:3]+late[:,:3],atol=1e-8,rtol=0)
    np.testing.assert_allclose(full[:,3],(12*short[:,3]+(108-t)*late[:,3])/(120-t),atol=1e-9)
    return {mode:int(rank(np.column_stack((full[:,0] if mode in ("air","both") else short[:,0],
                                           full[:,1:] if mode in ("water","both") else short[:,1:])),ids,parent)) for mode in MODES}


def run(root,seed,pilot):
    metrics,decisions=[],[]
    reference=pd.read_csv(planner.HERE/"exact_decisions.csv").query("method=='bundle' and seed==@seed")
    for stage in ("fit","check"):
        for world in planner.pi.WORLDS:
            info=planner.control.dose.program(root,f"s{seed}",stage,world)
            days,members,code,_,state,original,_=info
            _,_,_,paths,neutral,_=planner.grouped.load_run(root,seed,stage,world)
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                actions=f["actions"]
            stored=reference.query("stage==@stage and world==@world").set_index(["day","member","slot"])
            result={m:original.copy() for m in MODES}
            for r in np.flatnonzero(state["neighbors"]>0):
                pre={m:state["at45"][r]%2 for m in MODES}
                for j in (1,2,3):
                    t=15+6*((code[r]-1)//3)+j-1
                    candidates={p:alternatives(paths,actions,r,j,p,state["parent"][r],t) for p in set(pre.values())}
                    common=candidates[pre["short"]]
                    assert stored.loc[(days[r],members[r],j),"plan"]==common["short"]
                    for mode in MODES:
                        m=candidates[pre[mode]][mode]
                        decisions.append(dict(seed=seed,stage=stage,world=world,day=days[r],member=members[r],
                                              mode=mode,slot=j,prefix=pre[mode],mask=m,fixed_mask=common[mode],
                                              fixed_flow=paths[common[mode],r,t,0]))
                        pre[mode]=m%(2<<j)
                for m in MODES:
                    result[m][r]=pre[m]
            for mode,labels in result.items():
                trace=paths[labels,np.arange(len(days))]
                metrics.extend(planner.control.budget.measures(trace,neutral,dict(seed=seed,stage=stage,world=world,mode=mode)))
            if pilot:
                return
    out=root/"e581_terminal_information"/f"s{seed}"
    out.mkdir(exist_ok=True,parents=True)
    for name,table in (("metrics",metrics),("decisions",decisions)):
        pd.DataFrame(table).to_csv(out/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,choices=range(10,15))
    parser.add_argument("--pilot",action="store_true")
    a=parser.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions"):
            pd.concat([pd.read_csv(a.root/"e581_terminal_information"/f"s{s}"/f"{name}.csv",float_precision="round_trip") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
