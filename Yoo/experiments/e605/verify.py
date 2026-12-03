"""Audit temporal separation, candidate acceptance and physical outcomes from scalar paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e605 import neighbors as policy
from e581.verify import integrate
from e590.verify import scalar_case
from e592.verify import match

part=policy.part


def integers(value):
    return [] if pd.isna(value) else [int(i) for i in str(value).split("|")]


class OnlineRule:
    def __init__(self,predict,cutoff,parent,menu,natural):
        self.predict_cost=predict
        self.cutoff=cutoff
        self.parent=parent
        self.menu=menu
        self.natural=natural

    def predict(self,x):
        scores,_=self.predict_cost(self.cutoff,self.parent,x[0])
        if not self.menu or scores is None:
            return [self.natural]
        return [min([self.natural,*self.menu],key=lambda action:scores[action])]


def verify(root):
    log=part.read(HERE/"decisions.csv")
    prior=part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    table=part.read(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    bounds=part.read(HERE/"bounds.csv")
    baseline=part.read(policy.portfolio.HERE/"bounds.csv").query("scope=='path'")
    pair=bounds.query("anchor=='panel' and proposal==-2").groupby(["seed","horizon"]).feasible.all()
    np.testing.assert_array_equal(pair,baseline.set_index(["seed","horizon"]).loc[pair.index,"feasible"])
    predict=policy.memory(root)
    n=0
    for (seed,stage,world),g in log.groupby(["seed","stage","world"]):
        (day,member,route,paths,neutral),code,parent=scalar_case(root,seed,stage,world)
        ix=pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        rr=np.arange(len(day))
        first=prior.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(ix)
        programs=first.program.fillna(0).to_numpy(int)
        masks=route[27+part.late.options(programs),rr[:,None]]
        aligned=g.set_index(["day","member"]).reindex(ix)
        offers=[]
        for number,methods in policy.portfolio.SOURCES.items():
            old=part.read(HERE.parent/f"e{number}"/"decisions.csv").query("seed==@seed and stage==@stage and world==@world")
            for method in methods:
                selected=old.query("method==@method").set_index(["day","member"]).reindex(ix)["tail"].fillna(0)
                offers.append(selected.to_numpy(int))
        offers=np.array(offers).T
        choices={name:[[0] for _ in rr] for name in ("neighbor","natural","random_gate","random_matched")}
        live={}
        for r in np.flatnonzero(code):
            row=aligned.iloc[r]
            old=int(row.natural)
            assert old==offers[r,policy.REF]
            current=part.late.options(programs[[r]])[0]
            menu=[a for a,b in enumerate(current) if b not in current[offers[r]]]
            assert menu==integers(row.menu)
            date=np.datetime64(str(min(day) if stage=="check" else day[r]))
            cutoff=part.late.gate.monday(date)
            assert np.datetime64(row.cutoff)==cutoff
            for s in (row.donors_raw,row.donors_refit):
                if not pd.isna(s):
                    dates=str(s).split("|")
                    assert len(dates)==len(set(dates)) and (np.array(dates,dtype="datetime64[D]")+1<cutoff).all()
            scores,days=predict(cutoff,parent[r],first.iloc[r][part.FIELDS].to_numpy(float))
            assert days==([] if pd.isna(row.donors_raw) else [row.donors_raw,row.donors_refit])
            active=bool(menu and scores is not None)
            assert active==row.eligible
            best=min(menu,key=lambda a:scores[a]) if active else old
            changed=active and scores[best]<scores[old]
            chosen=best if changed else old
            alternatives=[a if scores[a]<scores[old] else old for a in menu] if active else []
            assert (best,chosen)==(row.candidate,row.chosen)
            assert alternatives==integers(row.random_gate_actions)
            assert set(integers(row.random_candidates))<=set(menu if active else [old])
            observed=paths[masks[r],r,:,0]
            assert row.novel_flow==all(not np.array_equal(observed[best],observed[t]) for t in offers[r])
            assert row.changed_flow==(not np.array_equal(observed[chosen],observed[old]))
            choices["natural"][r]=[old]
            choices["neighbor"][r]=[chosen]
            choices["random_gate"][r]=alternatives or [old]
            choices["random_matched"][r]=menu if changed else [old]
            live[r]=OnlineRule(predict,cutoff,parent[r],menu,old)
        for name,assignment in choices.items():
            for end in (95,120,191):
                total=np.zeros(4)
                for r,actions in enumerate(assignment):
                    traces=paths[masks[r,actions],r]
                    total+=integrate(traces,end)/len(rr)
                match(total,integrate(neutral,end),table.loc[seed,stage,world,name,end])
                n+=1
        if seed==14 and world=="raw" and stage=="fit":
            study=part.late.tree.dose.pi.HistoricalStudy(seed,root/"e605_verify")
            trace=part.late.replay(study,stage,world,code,parent,programs,live,first[part.FIELDS].to_numpy())
            selected=np.asarray(choices["neighbor"])[:,0]
            np.testing.assert_array_equal(trace,paths[masks[rr,selected],rr,:120])
    assert n==len(table)==240
    print(f"Verified {len(log)} decisions, {n} policy endpoints, and seed 14 raw fit online replay")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
