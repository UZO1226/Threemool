"""Exercise the proposal on live observations and audit randomized expectations."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e605 import neighbors as prior
from e605.verify import integers
from e581.verify import integrate
from e590.verify import scalar_case
from e592.verify import match

part=prior.part


class LiveRule:
    def __init__(self,predict,cutoff,parent,program,menu,natural):
        self.args=(cutoff,parent)
        self.predict_past=predict
        self.menu=menu
        self.natural=natural
        self.base=natural or 1+program%8

    def history_stat(self,cost):
        present=set(range(1,9))-set(self.menu)
        freq=np.zeros(9)
        for row in cost:
            for a in self.menu:
                if all(np.max(np.abs(row[a,:,0]-row[b,:,0]))>1e-7 for b in present):
                    freq[a]+=1
        return freq/len(cost)

    def decide(self,x):
        scores,_,freq=self.predict_past(*self.args,x,neighborhood_stat=self.history_stat)
        if not self.menu or scores is None:
            return self.natural,self.natural,[self.natural],np.nan
        # Averaging equal-weight date ties can change the last bit. Use the same
        # integer counts for the per-date proportion as the vectorized study.
        rank=np.min(freq,axis=0)
        best=min(self.menu,key=lambda a:(-rank[a],scores[a],a))
        use=best if scores[best]<scores[self.base] else self.natural
        gate=[a if scores[a]<scores[self.base] else self.natural for a in self.menu]
        return best,use,gate,rank[best]

    def predict(self,x):
        return [self.decide(x[0])[1]]


def verify(root):
    predict=prior.memory(root)
    logs=part.read(HERE/"decisions.csv")
    history=part.read(prior.HERE/"decisions.csv").set_index(["seed","stage","world","day","member"])
    previous=part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    scores=part.read(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    witnesses=part.read(HERE/"witness_choices.csv")
    physical=part.read(HERE/"witness_metrics.csv")
    bounds=part.read(HERE/"bounds.csv").set_index(["seed","stage","anchor","horizon"])
    totals=[]
    n=checked=0
    for (seed,stage,world),g in logs.groupby(["seed","stage","world"]):
        (day,member,route,paths,off),code,parent=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        index=pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        base=previous.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(index)
        prog=base.program.fillna(0).to_numpy(int)
        masks=route[27+part.late.options(prog),rr[:,None]]
        active=g.set_index(["day","member"]).reindex(index)
        assignments={name:[[0] for _ in day] for name in ("distinct","random_matched","random_gate")}
        live={}
        for r in rr[code!=0]:
            row=active.iloc[r]
            past=history.loc[seed,stage,world,day[r],member[r]]
            rule=LiveRule(predict,np.datetime64(past.cutoff),parent[r],prog[r],integers(past.menu),int(row.natural))
            candidate,chosen,gate,quality=rule.decide(base.iloc[r][part.FIELDS].to_numpy(float))
            assert (candidate,chosen)==(row.candidate,row.chosen)
            np.testing.assert_allclose(quality,row.rate,rtol=0,atol=1e-12)
            delivered=paths[masks[r],r,:,0]
            assert row.changed_flow==bool((delivered[chosen]!=delivered[rule.natural]).any())
            explicit=set(range(1,9))-set(rule.menu)
            assert row.novel_flow==all(not np.array_equal(delivered[candidate],delivered[a]) for a in explicit)
            live[r]=rule
            assignments["distinct"][r]=[chosen]
            assignments["random_gate"][r]=gate
            assignments["random_matched"][r]=rule.menu if chosen!=row.natural else [int(row.natural)]
        for name,actions in assignments.items():
            for end in (95,120,191):
                expected=sum(integrate(paths[masks[r,actions[r]],r],end) for r in rr)/len(rr)
                match(expected,integrate(off,end),scores.loc[seed,stage,world,name,end])
                n+=1
        local=witnesses.query("seed==@seed and stage==@stage and world==@world")
        for (anchor,horizon),group in local.groupby(["anchor","horizon"]):
            assert bounds.loc[(seed,stage,anchor,horizon),"feasible"]
            ids=group.set_index(["day","member"]).loc[index,"tail"].to_numpy(int)
            needed=0
            for r in rr:
                if not code[r]:
                    assert ids[r]==0
                    continue
                row=active.iloc[r]
                known=set(range(1,9))-set(live[r].menu) if anchor=="panel" else {live[r].base}
                explicit=lambda a: int(a) if a else 1+prog[r]%8
                assert explicit(ids[r]) in (known|{explicit(row.candidate)})
                flow=paths[masks[r,ids[r]],r,:,0]
                needed+=all(not np.array_equal(flow,paths[masks[r,a],r,:,0]) for a in known)
            totals.append(dict(seed=seed,stage=stage,world=world,anchor=anchor,horizon=horizon,outside=needed))
            trace=paths[masks[rr,ids],rr]
            records=physical.query("seed==@seed and stage==@stage and world==@world and anchor==@anchor and horizon==@horizon")
            assert len(records)==(2 if horizon=="original" else 3)
            for record in records.itertuples(index=False):
                neutral=integrate(off,record.end)
                delta=integrate(trace,record.end)-neutral
                saving=-100*delta[0]/neutral[0]
                assert saving>=.5-1e-9 and (delta[1:]<=part.LIMIT[1:]+1e-9).all()
                np.testing.assert_allclose([*delta,saving],[record.air,record.nh,record.do,record.mean_nh,record.saving],atol=1e-8,rtol=0)
                checked+=1
        if seed==14 and stage=="fit" and world=="raw":
            study=part.late.tree.dose.pi.HistoricalStudy(seed,root/"e607_verify")
            online=part.late.replay(study,stage,world,code,parent,prog,live,base[part.FIELDS].to_numpy())
            selected=np.asarray(assignments["distinct"])[:,0]
            np.testing.assert_array_equal(online,paths[masks[rr,selected],rr,:120])
    assert n==len(scores)==180
    assert checked==len(physical)
    sums=pd.DataFrame(totals)
    reached=sums.groupby(bounds.index.names).world.nunique().reindex(bounds.index,fill_value=0)
    np.testing.assert_array_equal(reached,2*bounds.feasible.astype(int))
    sums.to_csv(HERE/"witness_activity.csv",index=False)
    print(f"Verified {len(logs)} decisions, {n} endpoints, {checked} oracle endpoints and online seed 14 fit raw")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
