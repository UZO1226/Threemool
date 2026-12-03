"""Audit frozen rank mixtures, chronological support, expected costs and day-level draws."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e616 import mixture
from e581.verify import integrate
from e590.verify import scalar_case

part=mixture.part
KEY=["seed","stage","world"]
ID=["day","member"]
PC=[f"p{i}" for i in range(5)]
AC=[f"a{i}" for i in range(5)]
COLS=["air","nh","do","mean_nh"]


def verify(root):
    log=part.read(HERE/"decisions.csv")
    menu=part.read(mixture.shortlist.HERE/"menus.csv")
    sensor=part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    metric=part.read(HERE/"metrics.csv").set_index(KEY+["method","end"])
    lottery=part.read(HERE/"lottery.csv").set_index(KEY+["method","end","draw"]).sort_index()
    past=log.query("method=='table' and stage=='fit'")
    all_groups=log.groupby(KEY)
    cases={k:scalar_case(root,*k) for k in all_groups.groups}
    calendar=sorted({d for (case,_,_) in cases.values() for d in case[0]})
    training_days=sorted({d for (_,stage,_),(case,_,_) in cases.items() if stage=="fit" for d in case[0]})
    draws=pd.DataFrame(np.random.default_rng(616).uniform(size=(len(calendar),128)),index=calendar)
    memo={}
    checked=0
    for k,g in all_groups:
        seed,stage,world=k
        (day,member,routes,paths,off),code,parent=cases[k]
        rr=np.arange(len(day))
        index=pd.MultiIndex.from_arrays([day,member],names=ID)
        get=lambda df: df.query("seed==@seed and stage==@stage and world==@world",
                               local_dict=dict(seed=seed,stage=stage,world=world))
        src=get(sensor).set_index(ID).reindex(index)
        programs=src.program.fillna(0).to_numpy(int)
        masks=routes[27+part.late.options(programs),rr[:,None]]
        local=get(menu).groupby(ID)
        for method,policy in g.groupby("method"):
            aligned=policy.set_index(ID).reindex(index)
            prob=aligned[PC].fillna(0).to_numpy(float)
            prob[code==0,0]=1
            labels=aligned[AC].fillna(0).to_numpy(int)
            for r in rr[code!=0]:
                row=aligned.iloc[r]
                date=pd.Timestamp(str(day[r] if stage=="fit" else min(day)))
                cutoff=date-pd.Timedelta(days=date.weekday())
                assert cutoff==pd.Timestamp(row.cutoff)
                eligible=[d for d in training_days if pd.Timestamp(str(d))+pd.Timedelta(days=1)<cutoff]
                assert row.days==(len(eligible) if len(eligible)>=2 else 0)
                if row.days:
                    assert row.latest==max(eligible)
                q=(str(cutoff),parent[r])
                if q not in memo:
                    history=past[(past.parent==parent[r]) & past.day.isin(eligible)]
                    memo[q]=all(history.loc[history.world==w,"day"].nunique()>=2 for w in mixture.WORLDS)
                assert row.local==memo[q]
                options=local.get_group((day[r],member[r]))
                anchor=int(options.anchor.iloc[0])
                want=[anchor]
                for rank in range(1,5):
                    a=options[options["rank"]==rank]
                    want.append(int(a.action.iloc[0]) if len(a) else anchor)
                np.testing.assert_array_equal(labels[r],want)
            np.testing.assert_allclose(prob.sum(axis=1),1.,rtol=0,atol=1e-8)
            assert (prob>=0).all()
            for end in mixture.ENDS:
                base=integrate(off,end)
                absolute=np.array([[integrate(paths[masks[r,a],r][None],end) for a in row] for r,row in enumerate(labels)])
                diff=(prob[:,:,None]*absolute).sum(axis=1).mean(axis=0)-base
                record=metric.loc[(*k,method,end)]
                np.testing.assert_allclose(diff,record[COLS].to_numpy(float),rtol=0,atol=1e-8)
                check_values(diff[None,:],base,record.to_frame().T)
                checked+=1
                if method not in ("global","plan"):
                    continue
                uniforms=draws.loc[day].to_numpy()
                cumulative=prob.cumsum(axis=1)
                cumulative[:,-1]=1.
                selected=np.vstack([np.searchsorted(c,u,side="right") for c,u in zip(cumulative,uniforms)])
                samples=absolute[rr[:,None],selected].mean(axis=0)-base
                ref=lottery.loc[(*k,method,end)].sort_index()
                np.testing.assert_allclose(samples,ref[COLS],rtol=0,atol=1e-8)
                check_values(samples,base,ref)
                checked+=len(ref)
    assert log.query("stage=='check'").groupby(["method","parent"])[PC+["cutoff"]].nunique().le(1).all().all()
    assert checked==len(metric)+len(lottery)
    print(f"Verified {len(log)} active decisions, {len(metric)} expected endpoints and {len(lottery)} realized endpoints")


def check_values(delta,base,ref):
    saving=-100*delta[:,0]/base[0]
    water=(delta[:,1:]<=part.LIMIT[1:]+1e-9).all(axis=1)
    np.testing.assert_allclose(saving,ref.saving.to_numpy(float),rtol=0,atol=1e-8)
    np.testing.assert_array_equal(water,ref.water.to_numpy(bool))
    np.testing.assert_array_equal(water&(saving>=.5-1e-9),ref.half.to_numpy(bool))


if __name__=="__main__":
    verify(Path(sys.argv[1]))
