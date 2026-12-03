"""Audit the two oracle studies from scalar action masks and saved policy decisions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590.verify import scalar_case
from e581.verify import integrate
from e603 import portfolio

part = portfolio.part
KEY = ["seed","stage","world"]
TRIAL = ["day","member"]


def verify(root):
    directory = portfolio.HERE
    a = part.read(directory/"choices.csv")
    b = part.read(HERE/"choices.csv")
    results = [part.read(p/"metrics.csv") for p in (directory,HERE)]
    minima = part.read(HERE/"bounds.csv").set_index(["seed","stage","horizon"])
    changes = part.read(HERE/"escapes.csv")
    menus = part.read(directory/"menus.csv").set_index(KEY+TRIAL)
    after = part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    policies = pd.concat([part.read(HERE.parent/f"e{k}"/"decisions.csv").query("method in @methods")
                          for k,methods in portfolio.SOURCES.items()])
    plan_rows = a.query("scope=='plan'").merge(policies.loc[policies.method=="natural",KEY+TRIAL+["parent"]],on=KEY+TRIAL,
                                               how="left",validate="many_to_one")
    assert plan_rows.groupby(["seed","horizon","parent"],dropna=False).method.nunique().eq(1).all()
    paired = a.query("scope=='paired'")
    assert paired.groupby(["seed","horizon","stage",*TRIAL]).method.nunique().eq(1).all()
    policies = policies.set_index(KEY).sort_index()
    for trial,g in b.groupby(["seed","stage","horizon"]):
        assert g.outside.sum()==minima.loc[trial,"minimum"]
        e = changes.set_index(["seed","stage","horizon"]).index==trial
        actual = g.loc[g.outside,["world",*TRIAL]].to_numpy().tolist()
        given = changes.loc[e,["world",*TRIAL]].to_numpy().tolist()
        assert sorted(actual)==sorted(given)
    count = 0
    for trial,prior in after.groupby(KEY):
        seed,stage,world = trial
        (day,member,routes,paths,off),code,parent = scalar_case(root,*trial)
        index = pd.MultiIndex.from_arrays([day,member],names=TRIAL)
        active = code!=0
        planned = prior.set_index(TRIAL).reindex(index).program.fillna(0).to_numpy(int)
        rr = np.arange(len(day))
        masks = routes[27+part.late.options(planned),rr[:,None]]
        p = policies.loc[trial].reset_index()
        offered = np.zeros((len(day),len(portfolio.NAMES)),int)
        for j,method in enumerate(portfolio.NAMES):
            if method!="keep":
                offered[:,j] = p[p.method==method].set_index(TRIAL).reindex(index)["tail"].fillna(0)
        def flow_key(r,t):
            return tuple(paths[masks[r,t],r,:,0])
        offered_sets = [{flow_key(r,t) for t in offered[r]} for r in rr]
        for r in rr[active]:
            saved=menus.loc[(*trial,day[r],member[r])]
            assert (saved.offered,saved.available)==(len(offered_sets[r]),len({flow_key(r,t) for t in range(9)}))
        for i,data in enumerate((a,b)):
            local = data.query("seed==@seed and stage==@stage and world==@world")
            for group,rows in local.groupby(["horizon","scope"] if i==0 else ["horizon"]):
                horizon=group[0]
                chosen = rows.set_index(TRIAL).loc[index]
                labels = chosen["tail"].to_numpy(int)
                if i==0:
                    ids = [portfolio.NAMES.index(m) for m in chosen.method]
                    np.testing.assert_array_equal(labels,offered[rr,ids])
                else:
                    np.testing.assert_array_equal([flow_key(r,labels[r]) not in offered_sets[r] for r in rr],chosen.outside)
                trace=paths[masks[rr,labels],rr]
                records=results[i].query("seed==@seed and stage==@stage and world==@world and horizon==@horizon")
                if i==0:
                    records=records[records.scope==group[1]]
                for row in records.itertuples(index=False):
                    base=integrate(off,row.end)
                    delta=integrate(trace,row.end)-base
                    value=np.r_[-100*delta[0]/base[0],delta]
                    np.testing.assert_allclose(value,[row.saving,row.air,row.nh,row.do,row.mean_nh],atol=1e-8,rtol=0)
                    assert value[0]>=.5-1e-9 and (delta[1:]<=part.LIMIT[1:]+1e-9).all()
                    count+=1
    assert count==sum(map(len,results))
    print(f"Verified {len(menus)} menus and {count} physical endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
