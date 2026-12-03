"""Reconstruct sensor choices, check temporal separation and integrate true assignments."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e601 import augmented as aug
from e581.verify import integrate
from e590.verify import scalar_case
from e592.verify import match

part = aug.part


def verify(root):
    log = part.read(HERE/"decisions.csv")
    metrics = part.read(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    ref = part.read(aug.table.HERE/"metrics.csv").query("method=='pooled'").assign(method="old_pooled").set_index(metrics.index.names)
    cols = ["saving","air","nh","do","mean_nh"]
    np.testing.assert_allclose(ref[cols],metrics.loc[ref.index,cols],atol=1e-8,rtol=0)
    ck = log.query("stage=='check'").groupby(["method","parent"])
    assert ck[["col","threshold","left","right","cutoff"]].nunique().le(1).all().all()
    history = aug.donors(root,"natural")
    after = part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    count = 0
    stats = []
    for (seed,stage,world),g in log.groupby(["seed","stage","world"]):
        (day,member,routes,paths,off),code,parent = scalar_case(root,seed,stage,world)
        index = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        prior = after.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(index)
        programs = prior.program.fillna(0).to_numpy(int)
        rr = np.arange(len(day))
        masks = routes[27+part.late.options(programs),rr[:,None]]
        active = rr[code!=0]
        for method,sub in g.groupby("method"):
            labels = np.zeros(len(day),int)
            selected = sub.set_index(["day","member"]).reindex(index)
            permitted = np.zeros(len(day),bool)
            for r in active:
                row = selected.iloc[r]
                date = pd.Timestamp(str(day[r] if stage=="fit" else min(day)))
                cutoff = date-pd.Timedelta(days=date.weekday())
                assert pd.Timestamp(row.cutoff)==cutoff
                assert pd.isna(row.latest) or pd.Timestamp(row.latest)+pd.Timedelta(days=1)<cutoff
                past = history[(history.parent==parent[r])&(pd.to_datetime(history.day)+pd.Timedelta(days=1)<cutoff)]
                permitted[r] = all(past.loc[past.world==w,"day"].nunique()>=2 for w in ("raw","refit"))
                assert row.natural_support==permitted[r]
                labels[r] = row.left if row.col<0 or prior.iloc[r][part.FIELDS[int(row.col)]]<=row.threshold else row.right
                assert labels[r]==row["tail"]
            trace = paths[masks[rr,labels],rr]
            if method=="balanced" and seed==10 and world=="raw":
                rules = {}
                for r in active:
                    row = selected.iloc[r]
                    rules[r] = part.late.tree.Rule(int(row.col),row.threshold,int(row.left),int(row.right))
                study = part.late.tree.dose.pi.HistoricalStudy(seed,root/"e601_verify")
                online = part.late.replay(study,stage,world,code,parent,programs,rules,prior[part.FIELDS].to_numpy())
                np.testing.assert_array_equal(online,trace[:,:120])
            changed = (trace[:,:,0]!=paths[masks[rr,0],rr,:,0]).any(1)
            key = dict(seed=seed,stage=stage,world=world,method=method)
            stats.append(dict(**key,active=len(active),changed=changed.sum(),
                              changed_without_natural_support=(changed&~permitted).sum()))
            if method=="balanced_limited":
                b = g[g.method=="balanced"].set_index(["day","member"]).loc[index[active]]
                np.testing.assert_array_equal(labels[active],np.where(permitted[active],b["tail"],0))
            for end in (95,120,191):
                base = integrate(off,end)
                match(integrate(trace,end),base,metrics.loc[seed,stage,world,method,end])
                count+=1
                if method!="balanced":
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
                        outcomes.append(integrate(paths[masks[group,assigned],group],end))
                    average += np.mean(outcomes,axis=0)*len(group)/len(day)
                match(average,base,metrics.loc[seed,stage,world,"shuffle",end])
                count+=1
    assert count==len(metrics)==300
    pd.DataFrame(stats).to_csv(HERE/"activity.csv",index=False)
    print(f"Verified {len(log)} decisions, frozen check tables and {count} physical evaluations")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
