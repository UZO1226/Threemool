"""Audit deleted-date decisions and independently integrate the resulting routes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import stability

rec=stability.recover
prior=rec.phases.prior
KEY, ID = rec.KEY, rec.ID


def verify(root):
    log=pd.read_csv(HERE/"decisions.csv",keep_default_na=False)
    scores=pd.read_csv(HERE/"sensitivity.csv").groupby(KEY+ID)
    metric=pd.read_csv(HERE/"metrics.csv").set_index(KEY+["method","end"])
    donors=log.query("stage=='fit'")
    sensors=prior.part.read(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(KEY)
    cases=rec.load(root)
    sampled=0
    for key,block in log.groupby(KEY):
        audited_date=False
        (day,member,routes,paths,off),code,_=prior.scalar_case(root,*key)
        ix=pd.MultiIndex.from_arrays([day,member],names=ID)
        g, labels, *_ = cases[key]
        programs=sensors.get_group(key).set_index(ID).reindex(ix).program.fillna(0).to_numpy(int)
        rr=np.arange(len(day))
        masks=routes[27+prior.part.late.options(programs),rr[:,None]]
        probs={m:np.eye(9)[labels[:,0]].copy() for m in stability.METHODS}
        eligible=np.zeros(len(day),bool)
        for row in block.itertuples():
            r=ix.get_loc((row.day,row.member))
            anchor=row.anchor
            menu=list(map(int,row.menu.split("|")))
            np.testing.assert_array_equal(menu,np.unique(labels[r]))
            date=pd.Timestamp(str(row.day if key[1]=="fit" else min(day)))
            monday=date-pd.Timedelta(days=date.weekday())
            assert str(monday.date())==row.cutoff
            history=donors[(donors.parent==row.parent)&(pd.to_datetime(donors.day)+pd.Timedelta(days=1)<monday)]
            dates=sorted(history.day.unique())
            assert row.dates=="|".join(dates)
            valid=all(history.loc[history.world==w,"day"].nunique()>=3 for w in rec.mixture.WORLDS)
            assert row.supported==valid and anchor==labels[r,0]
            best=gate=anchor
            if valid:
                s=scores.get_group((*key,row.day,row.member))
                assert set(s.omitted)=={"full",*dates}
                assert s.groupby("omitted").action.apply(lambda x:sorted(x)==menu).all()
                worst=s.groupby("action")[["d_violation","d_air"]].max()
                best=min(menu,key=lambda a:(*worst.loc[a],a!=anchor,a))
                if tuple(worst.loc[row.full_action])<(0.,0.):
                    gate=row.full_action
                # For one query in each trial, physically remove a date from every training array.
                if len(menu)>1 and not audited_date:
                    removed=dates[0]
                    reduced={}
                    for k,(f,*arrays) in cases.items():
                        keep=(f.day!=removed).to_numpy() if k[1]=="fit" else np.ones(len(f),bool)
                        reduced[k]=(f[keep],*[a[keep] for a in arrays])
                    pred=rec.forecast(reduced,methods=("current","history"))(
                        np.datetime64(row.cutoff),row.parent,g.loc[r,rec.FEATURES].to_numpy(float))
                    v,air,_,_=rec.scores(pred,"history",anchor)
                    expected=s[s.omitted==removed].set_index("action").loc[menu]
                    np.testing.assert_allclose(np.column_stack((v[menu]-v[anchor],air[menu]-air[anchor])),
                                               expected[["d_violation","d_air"]],atol=2e-10,rtol=0)
                    sampled+=1
                    audited_date=True
            assert (gate,best)==(row.gate_action,row.rerank_action)
            assert row.supported_action==(row.full_action if valid else anchor)
            for method in ("full","supported","gate","rerank"):
                probs[method][r]=np.eye(9)[getattr(row,f"{method}_action")]
            eligible[r]=valid and len(menu)>1
            if best!=anchor:
                probs["matched"][r]=np.eye(9)[[a for a in menu if a!=anchor]].mean(axis=0)
        for d in set(day):
            group=np.flatnonzero((day==d)&eligible)
            if len(group):
                k=sum(probs["rerank"][r,labels[r,0]]==0 for r in group)
                for r in group:
                    other=np.setdiff1d(labels[r],labels[r,:1])
                    base=probs["table"][r]
                    probs["count"][r]=base+(np.eye(9)[other].mean(axis=0)-base)*k/len(group)
        for end in rec.mixture.ENDS:
            base=prior.integrate(off,end)
            absolute=np.array([[prior.integrate(paths[a,r][None],end) for a in masks[r]] for r in rr])
            for method,p in probs.items():
                diff=np.einsum("ra,ram->m",p,absolute)/len(rr)-base
                target=metric.loc[(*key,method,end)]
                np.testing.assert_allclose(diff,target[prior.COLS].to_numpy(float),rtol=0,atol=1e-8)
                prior.check_values(diff[None],base,target.to_frame().T)
    assert sampled==len(cases)
    print(f"Verified {len(log)} decisions, {sampled} date-removal refits and {len(metric)} endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
