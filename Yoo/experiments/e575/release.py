"""Locate days requiring different decisions within a date, then time the DO events."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e572 import grouped

control = grouped.authority


def calculate(root):
    cases = [grouped.load_run(root, 11, "fit", w) for w in control.dose.pi.WORLDS]
    days, members = cases[0][:2]
    for c in cases:
        np.testing.assert_array_equal(c[0],days)
        np.testing.assert_array_equal(c[1],members)
    rr = np.arange(len(days))
    dates, idx = np.unique(days, return_inverse=True)
    effects = np.concatenate([c[-1] for c in cases], axis=2)
    active = [d for d in dates if np.any(effects[:, days==d] != effects[:1, days==d])]
    subsets, witnesses, cells = [], [], []
    scores = {}
    for k in range(len(active)+1):
        for chosen in combinations(active,k):
            group = np.where(np.isin(days,chosen),len(dates)+rr,idx)
            best, pick = grouped.solve(effects,group)
            scores[chosen] = best
            label = " ".join(chosen)
            subsets.append(dict(released=label,n=k,water=np.isfinite(best),saving=best if np.isfinite(best) else np.nan,half=best>=.5-1e-8))
            if pick is None:
                continue
            for d in dates:
                if d not in chosen:
                    assert len(np.unique(pick[days==d])) == 1
            witnesses.extend(dict(released=label,day=d,member=m,program=p) for d,m,p in zip(days,members,pick))
            physical = []
            for world, (_,_,menu,paths,neutral,_) in zip(control.dose.pi.WORLDS,cases):
                physical.extend(control.budget.measures(paths[menu[pick,rr],rr],neutral,dict(released=label,world=world)))
            assert all(v["water"] for v in physical)
            np.testing.assert_allclose(min(v["saving"] for v in physical),best,atol=2e-7,rtol=0)
            cells.extend(physical)
    ref = pd.read_csv(grouped.HERE/"bounds.csv").query("seed==11 and stage=='fit'").set_index("scope")
    for chosen,scope in (((),"day"),(tuple(active),"member")):
        np.testing.assert_allclose(scores[chosen],ref.loc[scope,"saving"] if ref.loc[scope,"water"] else -np.inf,atol=2e-7)
    for selected,best in scores.items():
        for d in selected:
            assert best+2e-7 >= scores[tuple(x for x in selected if x!=d)]

    _,_,menu,paths,neutral,_ = cases[1]
    info = control.dose.program(root,"s11","fit","refit")
    code = info[2]
    trace = paths[menu,rr]
    rows_out,events = [],[]
    floor = pd.read_csv(HERE.parent/"e573"/"water_floors.csv").query("seed==11 and world=='refit'").set_index(["mode","end"])
    for end in (95,120):
        cost = ((trace[:,:,:end,2]>2).sum(2)-(neutral[:,:end,2]>2).sum(1))*15
        common, individual = np.zeros(len(rr),int), cost.argmin(0)
        for d in dates:
            ix = rr[days==d]
            common[ix] = cost[:,ix].sum(1).argmin()
        for labels,mode in ((common,"day"),(individual,"row")):
            np.testing.assert_allclose(cost[labels,rr].mean(),floor.loc[(mode,end),"do_min"],atol=1e-9)
        for r in rr:
            a,b = trace[common[r],r],trace[individual[r],r]
            t = 15+6*((code[r]-1)//3) if code[r] else 120
            if code[r]:
                np.testing.assert_array_equal(a[:t],b[:t])
            diff = (a[:end,2]>2).astype(int)-(b[:end,2]>2)
            net = int(cost[common[r],r]-cost[individual[r],r])
            assert net == 15*diff.sum() and net>=0
            rows_out.append(dict(day=days[r],member=members[r],end=end,common=common[r],separate=individual[r],
                                 common_do=cost[common[r],r],separate_do=cost[individual[r],r],recover_minutes=net,
                                 decision_step=t,do_before=a[t-1,2] if code[r] else np.nan,
                                 volume45=.25*a[t-3:t,0].sum() if code[r] else np.nan))
            for j in np.flatnonzero(diff):
                assert j>=t
                events.append(dict(day=days[r],member=members[r],end=end,step=j,minutes_after=15*(j+1-t),
                                   common_do=a[j,2],separate_do=b[j,2],neutral_do=neutral[r,j,2],difference=diff[j]))
    for name,records in (("subsets",subsets),("assignments",witnesses),("metrics",cells),("rows",rows_out),("events",events)):
        pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False)
    print("Active dates:", active, "subsets:",len(subsets),flush=True)


if __name__=="__main__":
    calculate(Path(sys.argv[1]))
