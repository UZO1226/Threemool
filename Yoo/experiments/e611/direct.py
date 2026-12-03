"""Compare explicit continuations on mature sensor neighbors within and outside plan support."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e605 import neighbors
from e609 import online
from e599 import support
from e438.certificate import physical

part=online.part
FIELDS=("air","nh","do","mean_nh")
MODES=("table","unsupported","supported","all","random_matched")


def run(root,pilot):
    predict=neighbors.memory(root)
    routers=part.read(online.HERE/"decisions.csv")
    history=routers.query("stage=='fit' and method=='natural'")
    reference=part.read(online.HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    metrics,records,gaps=[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,panel=online.routing.bank(root,seed,stage)
            frame=frame.reset_index(drop=True)
            ix=pd.MultiIndex.from_frame(frame[online.routing.KEYS])
            base={}
            for name in ("constant","pooled"):
                selected=routers.query("seed==@seed and stage==@stage and method==@name").set_index(online.routing.KEYS).reindex(ix)
                base[name]=selected["tail"].fillna(0).to_numpy(int)
            frame["cutoff"]=selected.cutoff.to_numpy()
            covered=support.coverage(frame,history,seed,"pooled")
            for world,case in zip(("raw","refit"),cases):
                day,member,routes,paths,off=case
                take=(frame.world==world).to_numpy()
                group=frame[take].reset_index(drop=True)
                rr=np.arange(len(day))
                active=rr[group.program.notna().to_numpy()]
                present=panel[take]
                cost={end:physical(paths[:,:,:end])[routes.T,rr[:,None]] for end in (95,120)}
                forecasts={}
                for r in active:
                    row=group.iloc[r]
                    cutoff=np.datetime64(row.cutoff,"D")
                    forecasts[r]=predict(cutoff,int(row.parent),row[part.FIELDS].to_numpy(float),
                                         neighborhood_stat=lambda c:c.mean(axis=0))
                for name,original in base.items():
                    nominal=original[take]
                    probs={mode:np.eye(9)[nominal] for mode in MODES}
                    key=dict(seed=seed,stage=stage,world=world,anchor=name)
                    for r in active:
                        row=group.iloc[r]
                        old=int(nominal[r])
                        keep=1+int(row.program)%8
                        original_id=old or keep
                        explicit=np.unique(np.where(present[r]==0,keep,present[r]))
                        assert original_id in explicit
                        scores,dates,est=forecasts[r]
                        best=original_id if scores is None else min(explicit,key=lambda a:(scores[a],a!=original_id,a))
                        chosen=old if best==original_id else best
                        supported=covered[take][r]
                        for mode in ("all","supported" if supported else "unsupported"):
                            probs[mode][r]=np.eye(9)[chosen]
                        if chosen!=old:
                            alternatives=explicit[explicit!=original_id]
                            probs["random_matched"][r]=np.bincount(alternatives,minlength=9)/len(alternatives)
                        actual=paths[routes[old,r],r,:,0]
                        changed=(paths[routes[chosen,r],r,:,0]!=actual).any()
                        records.append(dict(**key,day=day[r],member=member[r],parent=int(row.parent),cutoff=row.cutoff,
                                            supported=supported,has_history=scores is not None,initial=old,explicit=original_id,
                                            chosen=chosen,menu="|".join(map(str,explicit)),changed=changed,
                                            raw_dates=dates[0] if dates else "",refit_dates=dates[1] if dates else ""))
                        for j,end in enumerate((95,120)):
                            true=cost[end][r,chosen]-cost[end][r,old]
                            predicted=(est[("raw","refit").index(world)][best,j]-est[("raw","refit").index(world)][original_id,j]
                                       if scores is not None else np.full(4,np.nan))
                            gaps.append(dict(**key,day=day[r],member=member[r],end=end,supported=supported,
                                             **dict(zip(FIELDS,true)),**dict(zip(("pred_"+k for k in FIELDS),predicted))))
                    results=neighbors.evaluate(case,probs,key)
                    for res in results:
                        if res["method"]=="table":
                            old=reference.loc[seed,stage,world,name,res["end"]]
                            np.testing.assert_allclose([res[k] for k in (*FIELDS,"saving")],old[[*FIELDS,"saving"]].to_numpy(float),atol=1e-8,rtol=0)
                    metrics.extend(results)
            if pilot:
                return
    df=pd.DataFrame(metrics)
    for _,group in df.groupby(["seed","stage","world","anchor","end"]):
        g=group.set_index("method")[list(FIELDS)+["saving"]]
        np.testing.assert_allclose(g.loc["supported"]+g.loc["unsupported"]-g.loc["table"],g.loc["all"],atol=1e-8,rtol=0)
    for name,data in (("decisions",pd.DataFrame(records)),("gaps",pd.DataFrame(gaps)),("metrics",df)):
        data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
