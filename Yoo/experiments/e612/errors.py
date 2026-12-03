"""Separate uniform-menu and selection-specific physical prediction errors."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e611 import direct
from e581.verify import integrate
from e590.verify import scalar_case

part=direct.part
KEY=["seed","stage","world","day","member"]
FIELDS=direct.FIELDS


def audit(root,pilot):
    log=part.read(direct.HERE/"decisions.csv").query("anchor=='constant'")
    g611=part.read(direct.HERE/"gaps.csv").query("anchor=='constant'").set_index(KEY+["end"])
    sensors=part.read(part.late.HERE/"decisions.csv").query("method=='after'").set_index(KEY)
    predict=direct.neighbors.memory(root)
    rows=[]
    for (seed,stage,world),block in log.groupby(KEY[:3]):
        (day,member,routes,paths,_),code,parent=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        idx=pd.MultiIndex.from_arrays([[seed]*len(day),[stage]*len(day),[world]*len(day),day,member],names=KEY)
        source=sensors.reindex(idx)
        saved=block.set_index(KEY).reindex(idx)
        p=source.program.fillna(0).to_numpy(int)
        masks=routes[27+part.late.options(p),rr[:,None]]
        for r in rr[code!=0]:
            row=saved.iloc[r]
            scores,_,history=predict(np.datetime64(row.cutoff),parent[r],source.iloc[r][part.FIELDS].to_numpy(float),
                                     neighborhood_stat=lambda c:c.mean(axis=0))
            if scores is None:
                assert not row.has_history
                continue
            est=history[("raw","refit").index(world)]
            anchor=int(row.explicit)
            menu=list(map(int,str(row.menu).split("|")))
            best=min(menu,key=lambda a:(scores[a],a!=anchor,a))
            assert best==(int(row.chosen) or 1+p[r]%8)
            for end_idx,end in enumerate((95,120)):
                base=integrate(paths[masks[r,anchor],r][None],end)
                for action in menu:
                    delta=integrate(paths[masks[r,action],r][None],end)-base
                    pred=est[action,end_idx]-est[anchor,end_idx]
                    if action==best:
                        measured=g611.loc[seed,stage,world,day[r],member[r],end]
                        for v,cols in ((delta,FIELDS),(pred,["pred_"+k for k in FIELDS])):
                            np.testing.assert_allclose(v,measured[list(cols)].to_numpy(float),atol=1e-8,rtol=0)
                    rows.append(dict(seed=seed,stage=stage,world=world,day=day[r],member=member[r],end=end,
                                     supported=row.supported,parent=int(parent[r]),cutoff=row.cutoff,
                                     anchor=anchor,action=action,selected=action==best,switch=anchor!=best,
                                     **dict(zip(FIELDS,delta)),**dict(zip(["pred_"+k for k in FIELDS],pred))))
        if pilot:
            return
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"alternatives.csv",index=False)
    diff=df.query("switch and action!=anchor")
    key=KEY+["supported","end"]
    cols=[*FIELDS,*["pred_"+k for k in FIELDS]]
    avg=diff.groupby(key)[cols].mean()
    selected=diff[diff.selected].set_index(key)[cols].loc[avg.index]
    samples=[]
    for k in FIELDS:
        units=pd.DataFrame(dict(chosen=selected[k],predicted=selected["pred_"+k],uniform=avg[k],pred_uniform=avg["pred_"+k]))
        units["menu_error"]=units.uniform-units.pred_uniform
        units["chosen_error"]=units.chosen-units.predicted
        units["excess_error"]=units.chosen_error-units.menu_error
        units["real_gain"]=units.uniform-units.chosen
        units["expected_gain"]=units.pred_uniform-units.predicted
        np.testing.assert_allclose(units.expected_gain-units.real_gain,units.excess_error,atol=1e-9)
        samples.append(units.reset_index().assign(metric=k))
    used=pd.concat(samples)
    summary=[]
    for (stage,supported,end,k),g in used.groupby(["stage","supported","end","metric"]):
        fields=list(units.columns[:4])+["menu_error","chosen_error","excess_error","real_gain","expected_gain"]
        stats=g[fields].mean().to_dict()
        loo=[g[g.day!=d].excess_error.mean() for d in g.day.unique() if (g.day!=d).any()]
        summary.append(dict(stage=stage,supported=supported,end=end,metric=k,paths=len(g),dates=g.day.nunique(),**stats,
                            omit_date_min=min(loo),omit_date_max=max(loo)))
    pd.DataFrame(summary).to_csv(HERE/"summary.csv",index=False)
    # Aggregate all realized alternatives at the very same proposed switch locations.
    metrics=part.read(direct.HERE/"metrics.csv").query("anchor=='constant'").set_index(["seed","stage","world","method","end"])
    for (seed,stage,world,end,k),g in used.groupby(["seed","stage","world","end","metric"]):
        vals=[metrics.loc[seed,stage,world,m,end][k] for m in ("table","all","random_matched")]
        np.testing.assert_allclose([g.chosen.sum()/60,g.uniform.sum()/60],np.subtract(vals[1:],vals[0]),atol=1e-8,rtol=0)
    print(f"Verified {len(df)} candidate endpoints and paired differences against both e611 policies")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    audit(args.root,args.pilot)
