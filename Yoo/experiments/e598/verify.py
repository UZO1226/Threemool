"""Verify the frozen check-period table, support, and count-matched physical comparisons."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e596 import partition as part
from e581.verify import integrate
from e592.verify import match
from e590.verify import scalar_case


def run(root):
    logs = part.read(HERE/"decisions.csv")
    metrics = part.read(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    reference = part.read(part.late.HERE/"metrics.csv").query("method=='keep'").set_index(["seed","stage","world","method","end"])
    np.testing.assert_allclose(metrics.loc[reference.index,["air","nh","do","mean_nh","saving"]],reference[["air","nh","do","mean_nh","saving"]],atol=1e-8,rtol=0)
    training = part.read(part.late.HERE/"decisions.csv").query("stage=='fit' and method=='after'")
    parents = part.read(part.late.stump.HERE/"decisions.csv").query("stage=='fit' and method=='free_tree'")
    common = ["seed","world","day","member"]
    training = training.merge(parents[common+["parent"]],on=common,validate="one_to_one")
    training["date"] = training.day.to_numpy(dtype="datetime64[D]")
    check = logs.query("stage=='check'")
    assert check.groupby(["seed","method","parent"])[["col","threshold","left","right","cutoff"]].nunique().le(1).all().all()
    checked,stats = 0,[]
    for (seed,stage),log in logs.groupby(["seed","stage"]):
        frame,_ = part.load(root,seed,stage)
        for world in ("raw","refit"):
            (day,member,routes,paths,off),code,parent = scalar_case(root,seed,stage,world)
            rr = np.arange(len(day))
            f = frame[frame.world==world].reset_index()
            p = f.program.fillna(0).to_numpy(int)
            menu = routes[27+part.late.options(p).T,rr]
            mask0 = menu[0]
            first = min(day)
            active = rr[code!=0]
            records = log[log.world==world]
            for method,g in records.groupby("method"):
                entries = g.set_index(["day","member"])
                labels = np.zeros(len(day),int)
                supported = 0
                for r in active:
                    row = entries.loc[day[r],member[r]]
                    date = pd.Timestamp(str(day[r] if stage=="fit" else first))
                    cutoff = date-pd.Timedelta(days=date.weekday())
                    assert pd.Timestamp(row.cutoff)==cutoff
                    assert pd.isna(row.latest) or pd.Timestamp(row.latest)+pd.Timedelta(days=1)<cutoff
                    if method!='keep':
                        past = training[(training.date+pd.Timedelta(days=1)<cutoff)&(training.parent==row.parent)]
                        if method!="pooled":
                            past = past[past.seed==seed]
                        has = past.groupby("world").day.nunique().reindex(["raw","refit"],fill_value=0).min()>=2
                        supported += int(has)
                        if not has:
                            assert row.left==row.right==0
                        if row.col>=0:
                            var = part.FIELDS[int(row.col)]
                            for leaf in (past[var]<=row.threshold,past[var]>row.threshold):
                                assert past[leaf].groupby("world").day.nunique().reindex(["raw","refit"],fill_value=0).min()>=2
                    labels[r] = row.left if row.col<0 or f.loc[r,part.FIELDS[int(row.col)]]<=row.threshold else row.right
                    assert labels[r]==row["tail"]
                mask = menu[labels,rr]
                trace = paths[mask,rr]
                changed = (paths[mask0,rr,:,0]!=trace[:,:,0]).any(axis=1)
                assert not changed[code==0].any()
                stats.append(dict(seed=seed,stage=stage,world=world,method=method,active=len(active),
                                  supported=supported,changed=int(changed.sum()),nonzero=int((labels!=0).sum())))
                for end in (95,120,191):
                    base = integrate(off,end)
                    match(integrate(trace,end),base,metrics.loc[seed,stage,world,method,end])
                    checked+=1
                    if method!="sensor":
                        continue
                    average = np.zeros(4)
                    for date in np.unique(day):
                        group = rr[day==date]
                        sub = group[code[group]!=0]
                        local = np.flatnonzero(code[group]!=0)
                        outcomes = []
                        for values in set(permutations(labels[sub])):
                            assigned = labels[group].copy()
                            assigned[local] = values
                            outcomes.append(integrate(paths[menu[assigned,group],group],end))
                        average += np.mean(outcomes,axis=0)*len(group)/len(day)
                    match(average,base,metrics.loc[seed,stage,world,"shuffle",end])
                    checked+=1
    assert checked==len(metrics)==300
    pd.DataFrame(stats).to_csv(HERE/"activity.csv",index=False)
    print(f"Verified frozen tables and {checked} physical endpoints for {len(logs)} decisions")


if __name__=="__main__":
    run(Path(sys.argv[1]))
