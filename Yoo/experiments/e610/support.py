"""Audit attainable performance under observed-plan support and frozen sensor leaves."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e609 import online
from e599 import support as old

routing=online.routing
part=online.part
REF=online.REF


def run(root,pilot):
    log=part.read(online.HERE/"decisions.csv")
    history=log.query("stage=='fit' and method=='natural'")
    baseline=part.read(HERE.parent/"e607"/"bounds.csv").query("anchor=='panel'").set_index(["seed","stage","horizon"])
    measured=part.read(online.HERE/"activity.csv").set_index(["seed","stage","world","method"])
    bounds,physical,choices=[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,offers=routing.bank(root,seed,stage)
            rr=np.arange(len(frame))
            changed=[]
            for world,(day,_,masks,paths,_) in zip(("raw","refit"),cases):
                ix=np.arange(len(day))
                local=offers[frame.world==world]
                traces=paths[masks[local,ix[:,None]],ix[:,None]]
                difference=traces[:,:, :,0]!=traces[:,REF:REF+1,:,0]
                flag=difference.any(2)
                assert np.array_equal(flag,(traces!=traces[:,REF:REF+1]).any(axis=(2,3)))
                changed.extend(flag)
            changed=np.asarray(changed)
            for method in ("own","pooled"):
                trained=log.query("seed==@seed and stage==@stage and method==@method")
                g=frame.merge(trained[routing.KEYS+["cutoff","field","threshold","route"]].rename(
                    columns={"field":"router_field","threshold":"router_cut"}),on=routing.KEYS,how="left",validate="one_to_one")
                np.testing.assert_array_equal(g[routing.KEYS],frame[routing.KEYS])
                use=old.coverage(g,history,seed,method)
                for world in ("raw","refit"):
                    assert use[g.world==world].sum()==measured.loc[seed,stage,world,method].supported
                assert (g.loc[~use & g.program.notna(),"route"]==REF).all()
                col=g.router_field.fillna(-1).to_numpy(int)
                side=(col<0)|(g[part.FIELDS].to_numpy()[rr,col]<=g.router_cut.to_numpy())
                group=g[["cutoff","parent"]].fillna({"cutoff":"inactive","parent":-1}).assign(side=side)
                for horizon in ("original","long"):
                    cost=routing.portfolio.support.shared.effects(cases,horizon)[rr[:,None],offers]
                    ids,n=old.minimum(cost,changed,use)
                    assert (ids is not None)==baseline.loc[seed,stage,horizon].feasible
                    key=dict(seed=seed,stage=stage,horizon=horizon,method=method)
                    base_allowed=np.broadcast_to(np.arange(10),(len(rr),10)).copy()
                    base_allowed[~use]=REF
                    restricted=cost[rr[:,None],base_allowed]
                    for scope in ("path","plan","leaf"):
                        obtained=ids
                        if scope!="path":
                            obtained=None
                            if n==0:
                                cols=["cutoff","parent"]+(["side"] if scope=="leaf" else [])
                                route=routing.portfolio.grouped_choice(group,restricted,cols)
                                if route is not None:
                                    obtained=base_allowed[rr,route]
                        if scope=="path":
                            supported_ok=n==0
                        else:
                            supported_ok=obtained is not None
                        bounds.append(dict(**key,scope=scope,available=obtained is not None,supported_only=supported_ok,
                                           minimum=n if scope=="path" else np.nan))
                        if obtained is None:
                            continue
                        count=(changed[rr,obtained]&~use).sum()
                        assert count==(n if scope=="path" else 0)
                        tail=offers[rr,obtained]
                        constant=np.column_stack([-np.ones(len(rr)),np.zeros(len(rr)),tail,tail])
                        rows,_=part.audit(g,cases,constant,horizon,key|dict(scope=scope))
                        physical.extend(rows)
                        choices.append(g[routing.KEYS].assign(**key,scope=scope,supported=use,side=side,
                                       parent=g.parent,cutoff=g.cutoff,route=obtained,tail=tail,outside=changed[rr,obtained]&~use))
            if pilot:
                return
    b=pd.DataFrame(bounds)
    pivot=b.pivot(index=["seed","stage","horizon","method"],columns="scope",values="supported_only")
    assert (pivot.plan<=pivot.leaf).all() and (pivot.leaf<=pivot.path).all()
    for name,df in (("bounds",b),("choices",pd.concat(choices)),("metrics",pd.DataFrame(physical))):
        df.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
