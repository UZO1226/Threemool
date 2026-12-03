"""Test the authority of the accept-or-retain gate against all ten candidate rules."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e604 import omissions
from e608 import routing
from e611 import direct

part=routing.part


def bank(root,seed,stage):
    frame,cases,offers=routing.bank(root,seed,stage)
    src=part.read(direct.HERE/"decisions.csv").query("seed==@seed and stage==@stage and anchor=='constant'")
    labels=src.set_index(routing.KEYS).reindex(pd.MultiIndex.from_frame(frame[routing.KEYS]))
    np.testing.assert_array_equal(labels.chosen.notna(),frame.program.notna())
    pair=labels[["initial","chosen"]].fillna(0).to_numpy(int)
    all_ids=np.column_stack((pair,offers))
    flags=[]
    for world,case in zip(("raw","refit"),cases):
        day,_,routes,paths,_=case
        rr=np.arange(len(day))
        local=all_ids[frame.world==world]
        traces=paths[routes[local,rr[:,None]],rr[:,None]]
        same=(traces[:,:,None,:,0]==traces[:,None,:2,:,0]).all(axis=-1)
        for j in range(2):
            np.testing.assert_array_equal(same[:,:,j],(traces==traces[:,j:j+1]).all(axis=(2,3)))
        assert same[:,2:].any(axis=1).all()
        flags.extend(~same.any(axis=2))
    return frame,cases,all_ids,np.asarray(flags)


def run(root,pilot):
    reference=part.read(HERE.parent/"e607"/"bounds.csv").query("anchor=='panel'").set_index(["seed","stage","horizon"])
    bounds,metrics,witness,excluded=[],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,offers,missed=bank(root,seed,stage)
            rr=np.arange(len(frame))
            for horizon in ("original","long"):
                key=dict(seed=seed,stage=stage,horizon=horizon)
                cost=routing.portfolio.support.shared.effects(cases,horizon)[rr[:,None],offers]
                ids,n=omissions.solve(cost,missed)
                pair,_=omissions.solve(cost[:,:2],missed[:,:2])
                assert (ids is not None)==reference.loc[seed,stage,horizon].feasible
                assert (pair is not None)==(n==0)
                bounds.append(dict(**key,pair=pair is not None,full=ids is not None,minimum=n))
                if ids is None:
                    continue
                for scope,pick in (("full",ids),("pair",pair)):
                    if pick is None:
                        continue
                    tails=offers[rr,pick]
                    rules=np.column_stack([-np.ones(len(rr)),np.zeros(len(rr)),tails,tails])
                    physical,rows=part.audit(frame,cases,rules,horizon,key|dict(scope=scope))
                    metrics.extend(physical)
                    witness.append(rows.assign(slot=pick,initial=offers[:,0],proposal=offers[:,1],outside=missed[rr,pick]))
                for r in rr[missed[rr,ids]]:
                    _,alternative=omissions.solve(cost,missed,r)
                    assert alternative is None or alternative>=n
                    info=frame.loc[r,routing.KEYS+["parent"]].to_dict()
                    excluded.append(dict(**key,**info,tail=offers[r,ids[r]],initial=offers[r,0],proposal=offers[r,1],
                                         minimum_without=alternative,necessary=alternative is None))
            if pilot:
                return
    for name,df in (("bounds",pd.DataFrame(bounds)),("metrics",pd.DataFrame(metrics)),
                    ("choices",pd.concat(witness)),("excluded",pd.DataFrame(excluded))):
        df.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
