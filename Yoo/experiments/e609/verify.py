"""Check the chronology and independently integrate the time-forward decision tables."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e609 import online
from e590.verify import scalar_case
from e581.verify import integrate
from e592.verify import match

part=online.part
KEY=["seed","stage","world","day","member"]


def verify(root):
    log=part.read(HERE/"decisions.csv")
    metrics=part.read(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    past=log.query("method=='natural' and stage=='fit'")
    previous=part.read(part.late.HERE/"decisions.csv").query("method=='after'").set_index(KEY)
    panel=[]
    for num,methods in online.routing.portfolio.SOURCES.items():
        f=part.read(HERE.parent/f"e{num}"/"decisions.csv")
        panel.extend(f[f.method==m].set_index(KEY)["tail"] for m in methods)
    panel.append(part.read(HERE.parent/"e607"/"decisions.csv").set_index(KEY).candidate)
    panel=pd.concat(panel,axis=1)
    stats=[]
    n=0
    for (seed,stage,world),rows in log.groupby(KEY[:3]):
        (day,member,routes,paths,off),code,parent=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        index=pd.MultiIndex.from_arrays([[seed]*len(rr),[stage]*len(rr),[world]*len(rr),day,member],names=KEY)
        f=previous.reindex(index)
        per_row=panel.reindex(index).fillna(0).to_numpy(int)
        route=routes[27+part.late.options(f.program.fillna(0).to_numpy(int)),rr[:,None]]
        active=rr[code!=0]
        ref=paths[route[rr,per_row[:,online.REF]],rr,:,0]
        for method,g in rows.groupby("method"):
            selected=np.full(len(rr),online.REF,int)
            aligned=g.set_index(KEY).reindex(index)
            covered=0
            for r in active:
                row=aligned.iloc[r]
                date=pd.Timestamp(str(min(day) if stage=="check" else day[r]))
                cutoff=date-pd.Timedelta(days=date.weekday())
                assert cutoff==pd.Timestamp(row.cutoff)
                assert pd.isna(row.latest) or pd.Timestamp(row.latest)+pd.Timedelta(days=1)<cutoff
                h=past[(past.parent==parent[r]) & (pd.to_datetime(past.day)+pd.Timedelta(days=1)<cutoff)]
                if method=="own":
                    h=h[h.seed==seed]
                support=h.groupby("world").day.nunique().reindex(["raw","refit"],fill_value=0).min()>=2
                covered+=int(support)
                if not support:
                    assert row.route==online.REF
                selected[r]=row.left if row.field<0 or f.iloc[r][part.FIELDS[int(row.field)]]<=row.threshold else row.right
                assert selected[r]==row.route and row["tail"]==per_row[r,selected[r]]
            tails=per_row[rr,selected]
            trace=paths[route[rr,tails],rr]
            stats.append(dict(seed=seed,stage=stage,world=world,method=method,
                              active=len(active),supported=covered,extra=(selected==9).sum(),
                              switched=(selected!=online.REF).sum(),changed=(trace[:,:,0]!=ref).any(axis=1).sum()))
            for end in (95,120,191):
                base=integrate(off,end)
                match(integrate(trace,end),base,metrics.loc[seed,stage,world,method,end])
                n+=1
                if method!="pooled":
                    continue
                total=np.zeros(4)
                for date in np.unique(day):
                    ix=rr[day==date]
                    local=np.flatnonzero(code[ix]!=0)
                    outcomes=[]
                    for perm in set(permutations(selected[ix[local]])):
                        pick=selected[ix].copy()
                        pick[local]=perm
                        ids=per_row[ix,pick]
                        outcomes.append(integrate(paths[route[ix,ids],ix],end))
                    total+=len(ix)/len(rr)*np.mean(outcomes,axis=0)
                match(total,base,metrics.loc[seed,stage,world,"shuffle",end])
                n+=1
    cs=log.query("stage=='check'")
    for method,g in cs.groupby("method"):
        groups=["parent","seed"] if method=="own" else ["parent"]
        assert g.groupby(groups)[["field","threshold","left","right","cutoff"]].nunique().le(1).all().all()
    assert n==len(metrics)==360
    pd.DataFrame(stats).to_csv(HERE/"activity.csv",index=False)
    print(f"Verified {len(log)} decisions, frozen confirmation tables, natural fallback, {n} physical endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
