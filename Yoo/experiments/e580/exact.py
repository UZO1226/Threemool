"""Compare the two planning protocols with matched exact three-hour counterfactual costs."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e580 import planner


def run(root):
    results,choices=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in planner.pi.WORLDS:
                info=planner.control.dose.program(root,f"s{seed}",stage,world)
                day,member,code,_,state,original,ref=info
                _,_,_,paths,neutral,_=planner.grouped.load_run(root,seed,stage,world)
                with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                    actions=f["actions"]
                active=np.flatnonzero(state["neighbors"]>0)
                for method in planner.METHODS:
                    picked=original.copy()
                    for r in active:
                        prefix=state["at45"][r]%2
                        parent=int(state["parent"][r])
                        for j in (1,2,3):
                            t=15+6*((code[r]-1)//3)+j-1
                            masks=[m for m in range(15) if m%(1<<j)==prefix and (m^parent).bit_count()<=2 and m.bit_count()<=3]
                            maskbits=15
                            if method=="single":
                                masks=sorted({m%(2<<j) for m in masks})
                                maskbits=1<<j
                            base=planner.tail(actions,r,prefix,j)
                            reference=planner.physical(paths[base,r,t:t+planner.HORIZON])
                            ranking=[]
                            for m in masks:
                                route=m if method=="bundle" else planner.tail(actions,r,m,j+1)
                                cost=planner.physical(paths[route,r,t:t+planner.HORIZON])-reference
                                v=max(0,cost[1]/15,cost[2]/15,(cost[3]-.05)/.05)
                                ranking.append((round(v,9),round(cost[0],8),((m^parent)&maskbits).bit_count(),m))
                            mask=min(ranking)[-1]
                            choices.append(dict(seed=seed,stage=stage,world=world,day=day[r],member=member[r],
                                                method=method,slot=j,prefix=prefix,plan=mask))
                            prefix=mask%(2<<j)
                        picked[r]=prefix
                    trace=paths[picked,np.arange(len(day))]
                    results.extend(planner.control.budget.measures(trace,neutral,dict(seed=seed,stage=stage,world=world,method=method)))
    pd.DataFrame(results).to_csv(HERE/"exact_metrics.csv",index=False)
    pd.DataFrame(choices).to_csv(HERE/"exact_decisions.csv",index=False)


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("root",type=Path)
    run(arg.parse_args().root)
