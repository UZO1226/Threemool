"""Verify support dates, learned leaves, minimum-change witnesses and physical budgets."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e609 import online
from e590.verify import scalar_case
from e581.verify import integrate

part=online.part
TRIAL=["seed","stage","world"]
ID=["day","member"]
KEY=["seed","stage","horizon","method","scope"]


def verify(root):
    log=part.read(HERE/"choices.csv")
    bounds=part.read(HERE/"bounds.csv").set_index(KEY)
    metrics=part.read(HERE/"metrics.csv").set_index(KEY+["world","end"])
    trained=part.read(online.HERE/"decisions.csv")
    dates=trained.query("stage=='fit' and method=='natural'")
    saved=part.read(part.late.HERE/"decisions.csv").query("method=='after'").set_index(TRIAL+ID)
    panel=[]
    for number,methods in online.routing.portfolio.SOURCES.items():
        source=part.read(HERE.parent/f"e{number}"/"decisions.csv")
        panel.extend(source.query("method==@m").set_index(TRIAL+ID)["tail"] for m in methods)
    panel.append(part.read(HERE.parent/"e607"/"decisions.csv").set_index(TRIAL+ID).candidate)
    panel=pd.concat(panel,axis=1)
    for scope in ("plan","leaf"):
        groups=KEY+["cutoff","parent"]+(["side"] if scope=="leaf" else [])
        cases=log.query("scope==@scope and supported")
        assert cases.groupby(groups).route.nunique().eq(1).all()
    sizes=log.groupby(KEY).size().reindex(bounds.index,fill_value=0)
    np.testing.assert_array_equal(sizes,bounds.available.astype(int)*120)
    outside=log.query("scope=='path'").groupby(KEY).outside.sum()
    np.testing.assert_array_equal(outside,bounds.loc[outside.index,"minimum"])
    n=0
    for (seed,stage,world),g in log.groupby(TRIAL):
        (day,member,routes,paths,off),code,parent=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        ix=pd.MultiIndex.from_arrays([[seed]*len(rr),[stage]*len(rr),[world]*len(rr),day,member],names=TRIAL+ID)
        index=pd.MultiIndex.from_arrays([day,member],names=ID)
        f=saved.reindex(ix)
        mask=routes[27+part.late.options(f.program.fillna(0).to_numpy(int)),rr[:,None]]
        proposals=panel.reindex(ix).fillna(0).to_numpy(int)
        for method,m in g.groupby("method"):
            tt=trained.query("method==@method").set_index(TRIAL+ID).reindex(ix)
            donors=dates.query("seed==@seed") if method=="own" else dates
            supported=np.zeros(len(day),bool)
            side=np.ones(len(day),bool)
            for r in rr[code!=0]:
                row=tt.iloc[r]
                date=pd.Timestamp(str(min(day) if stage=="check" else day[r]))
                cutoff=date-pd.Timedelta(days=date.weekday())
                assert cutoff==pd.Timestamp(row.cutoff)
                h=donors[(donors.parent==parent[r]) & (pd.to_datetime(donors.day)+pd.Timedelta(days=1)<cutoff)]
                supported[r]=all(h[h.world==w].day.nunique()>=2 for w in ("raw","refit"))
                side[r]=row.field<0 or f.iloc[r][part.FIELDS[int(row.field)]]<=row.threshold
            for (horizon,scope),rows in m.groupby(["horizon","scope"]):
                chosen=rows.set_index(ID).loc[index]
                np.testing.assert_array_equal(chosen.supported,supported)
                np.testing.assert_array_equal(chosen.side,side)
                route=chosen.route.to_numpy(int)
                tail=proposals[rr,route]
                np.testing.assert_array_equal(chosen["tail"],tail)
                trace=paths[mask[rr,tail],rr]
                reference=paths[mask[rr,proposals[:,online.REF]],rr]
                np.testing.assert_array_equal((trace[:,:,0]!=reference[:,:,0]).any(1)&~supported,chosen.outside)
                if scope!="path":
                    assert (route[~supported]==online.REF).all()
                for end in part.late.early.evening.scenarios(horizon):
                    base=integrate(off,end)
                    delta=integrate(trace,end)-base
                    saving=-100*delta[0]/base[0]
                    row=metrics.loc[seed,stage,horizon,method,scope,world,end]
                    np.testing.assert_allclose([*delta,saving],row[["air","nh","do","mean_nh","saving"]],atol=1e-8,rtol=0)
                    assert saving>=.5-1e-9 and (delta[1:]<=part.LIMIT[1:]+1e-9).all()
                    n+=1
    assert n==len(metrics)
    print(f"Verified {len(log)} choices and {n} physical endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
