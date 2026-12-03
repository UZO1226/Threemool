"""Check shared training support, stored commands, delayed effects and endpoint scores."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import recover

ph = recover.phases
KEY, ID = ph.KEY, ph.ID
methods = ["table",*recover.WIDTH,"matched"]


def audit(root):
    decisions = pd.read_csv(HERE/"decisions.csv",keep_default_na=False)
    past = decisions.query("stage=='fit' and method=='current'")
    costs = pd.read_csv(HERE/"recovery.csv").set_index([*KEY,"method",*ID,"action","end"]).sort_index()
    metrics = pd.read_csv(HERE/"metrics.csv").set_index([*KEY,"method","end"]).sort_index()
    prior = ph.prior
    sensors = prior.part.read(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(KEY)
    ranks = pd.read_csv(prior.HERE/"decisions.csv").query("method=='plan'").groupby(KEY)
    seen = 0
    for key,block in decisions.groupby(KEY):
        ix,obs,phase,_ = ph.extract(root,key,sensors,ranks)
        rank = ranks.get_group(key).set_index(ID).reindex(ix)[prior.AC].fillna(0).to_numpy(int)
        probabilities = {m:np.tile(np.eye(5)[0],(len(obs),1)) for m in methods}
        for m,policy in block.groupby("method"):
            assert len(policy)==obs.active.sum()
            for row in policy.itertuples():
                r=ix.get_loc((row.day,row.member))
                menu=np.unique(rank[r])
                assert list(menu)==list(map(int,row.menu.split("|"))) and rank[r,0]==row.anchor
                date = pd.Timestamp(row.day if key[1]=="fit" else obs.day.min())
                monday=date-pd.Timedelta(days=date.weekday())
                assert str(monday.date())==row.cutoff
                available = past[(past.parent==row.parent) & (pd.to_datetime(past.day)+pd.Timedelta(days=1)<monday)]
                groups=[set(available.loc[available.world==world,"day"]) for world in recover.mixture.WORLDS]
                supported = min(map(len,groups))>=2
                for record, dates in zip([row.raw_days,row.refit_days],groups):
                    found = record.split("|") if record else []
                    assert len(set(found))==len(found)==(int(np.ceil(np.sqrt(len(dates)))) if supported else 0)
                    assert set(found)<=dates
                assert row.selected in menu and (supported or row.selected==row.anchor)
                probabilities[m][r]=np.eye(5)[list(rank[r]).index(row.selected)]
                if m=="history" and row.selected!=row.anchor:
                    alternatives=menu[menu!=row.anchor]
                    probabilities["matched"][r]=np.eye(5)[[list(rank[r]).index(a) for a in alternatives]].mean(axis=0)
                if supported:
                    for action in menu[menu!=row.anchor]:
                        chosen=list(rank[r]).index(action)
                        expected=(phase[r,chosen,2:]-phase[r,0,2:]).sum(axis=0)
                        rows=costs.loc[(*key,m,row.day,row.member,action)].loc[list(ph.ENDS)]
                        np.testing.assert_allclose(rows[ph.FIELDS],expected,rtol=0,atol=1e-8)
                        assert (rows.chosen==(row.selected==action)).all()
                        seen+=len(rows)
        # Reconstruct all three endpoints using the independent scalar routing implementation.
        (day,member,routes,paths,neutral),_,_=prior.scalar_case(root,*key)
        ordered=sensors.get_group(key).set_index(ID).reindex(ix)
        programs=ordered.program.fillna(0).to_numpy(int)
        rr=np.arange(len(obs))
        masks=routes[27+prior.part.late.options(programs),rr[:,None]]
        trace=paths[masks[rr[:,None],rank],rr[:,None]]
        for end in recover.mixture.ENDS:
            baseline=prior.integrate(neutral,end)
            totals=np.stack([[prior.integrate(t[None],end) for t in row] for row in trace])
            for method,probs in probabilities.items():
                diff=np.einsum("ra,ram->m",probs,totals)/len(obs)-baseline
                rec=metrics.loc[(*key,method,end)]
                np.testing.assert_allclose(diff,rec[ph.FIELDS].to_numpy(float),rtol=0,atol=1e-8)
                prior.check_values(diff[None],baseline,rec.to_frame().T)
    assert seen==len(costs)
    print(f"Verified {len(decisions)} active decisions, {seen} paired delayed costs and {len(metrics)} endpoints")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
