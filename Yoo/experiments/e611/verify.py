"""Independently check the support boundary, choices, paired deltas and physical outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e611 import direct
from e581.verify import integrate
from e590.verify import scalar_case
from e592.verify import match

part=direct.part
ID=["day","member"]
KEY=["seed","stage","world"]


class Rule:
    def __init__(self,predict,cutoff,parent,keep,old,menu):
        self.predict_past=predict
        self.cutoff=cutoff
        self.parent=parent
        self.keep=keep
        self.old=old
        self.menu=menu

    def predict(self,x):
        scores,_=self.predict_past(self.cutoff,self.parent,x[0])
        baseline=self.old or self.keep
        if scores is None:
            return [self.old]
        action=min([baseline,*self.menu],key=lambda a:(scores[a],a!=baseline,a))
        return [self.old if action==baseline else action]


def verify(root):
    log=part.read(HERE/"decisions.csv")
    gaps=part.read(HERE/"gaps.csv").set_index(KEY+["anchor",*ID,"end"])
    table=part.read(HERE/"metrics.csv").set_index(KEY+["anchor","method","end"])
    sensors=part.read(part.late.HERE/"decisions.csv").query("method=='after'").set_index(KEY+ID)
    training=part.read(direct.online.HERE/"decisions.csv").query("stage=='fit' and method=='natural'")
    predict=direct.neighbors.memory(root)
    total=0
    for (seed,stage,world),group in log.groupby(KEY):
        (day,member,routes,paths,off),code,parent=scalar_case(root,seed,stage,world)
        rr=np.arange(len(day))
        index=pd.MultiIndex.from_arrays([day,member],names=ID)
        ix=pd.MultiIndex.from_arrays([[seed]*len(rr),[stage]*len(rr),[world]*len(rr),day,member],names=KEY+ID)
        src=sensors.reindex(ix)
        program=src.program.fillna(0).to_numpy(int)
        masks=routes[27+part.late.options(program),rr[:,None]]
        for anchor,g in group.groupby("anchor"):
            aligned=g.set_index(ID).reindex(index)
            plans={mode:[[0] for _ in rr] for mode in direct.MODES}
            rules={}
            for r in rr[code!=0]:
                row=aligned.iloc[r]
                date=pd.Timestamp(str(min(day) if stage=="check" else day[r]))
                monday=date-pd.Timedelta(days=date.weekday())
                assert monday==pd.Timestamp(row.cutoff)
                history=training[(training.parent==parent[r]) & (pd.to_datetime(training.day)+pd.Timedelta(days=1)<monday)]
                supported=all(history.loc[history.world==w,"day"].nunique()>=2 for w in ("raw","refit"))
                assert supported==row.supported
                for dates in (row.raw_dates,row.refit_dates):
                    if not pd.isna(dates):
                        assert (np.array(str(dates).split("|"),dtype="datetime64[D]")+1<np.datetime64(row.cutoff)).all()
                menu=list(map(int,str(row.menu).split("|")))
                old=int(row.initial)
                rules[r]=Rule(predict,np.datetime64(row.cutoff),parent[r],1+program[r]%8,old,menu)
                x=src.iloc[r][part.FIELDS].to_numpy(float)[None]
                chosen=rules[r].predict(x)[0]
                assert chosen==row.chosen
                traces=paths[masks[r,[old,chosen]],r]
                assert row.changed==bool((traces[0,:,0]!=traces[1,:,0]).any())
                for end in (95,120):
                    delta=integrate(traces[1:],end)-integrate(traces[:1],end)
                    target=gaps.loc[seed,stage,world,anchor,day[r],member[r],end]
                    np.testing.assert_allclose(delta,target[list(direct.FIELDS)].to_numpy(float),atol=1e-8,rtol=0)
                for mode in direct.MODES:
                    plans[mode][r]=[old]
                plans["all"][r]=[chosen]
                plans["supported" if supported else "unsupported"][r]=[chosen]
                if chosen!=old:
                    plans["random_matched"][r]=[a for a in menu if a!=row.explicit]
            for mode,selected in plans.items():
                for end in (95,120,191):
                    actual=sum(integrate(paths[masks[r,selected[r]],r],end) for r in rr)/len(rr)
                    match(actual,integrate(off,end),table.loc[seed,stage,world,anchor,mode,end])
                    total+=1
            if (seed,stage,world,anchor)==(14,"fit","raw","constant"):
                study=part.late.tree.dose.pi.HistoricalStudy(seed,root/"e611_verify")
                online=part.late.replay(study,stage,world,code,parent,program,rules,src[part.FIELDS].to_numpy())
                labels=np.asarray(plans["all"])[:,0]
                np.testing.assert_array_equal(online,paths[masks[rr,labels],rr,:120])
    assert total==len(table)==600
    print(f"Verified {len(log)} decisions, {len(gaps)} paired endpoint deltas, {total} policy endpoints and live replay")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
