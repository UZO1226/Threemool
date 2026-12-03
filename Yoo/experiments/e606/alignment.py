"""Use the current plan's explicit tail when estimating the value of retaining it."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e605 import neighbors as prior
from e605.verify import integers
from e581.verify import integrate

part=prior.part


def donor_identity(root):
    total=0
    for seed in range(10,15):
        for frame,cost,_ in prior.aug.bank(root,seed)["balanced"]:
            active=np.flatnonzero(frame.program.notna())
            ids=1+frame.program.iloc[active].to_numpy(int)%8
            np.testing.assert_array_equal(cost[active,0],cost[active,ids])
            total+=len(active)
    return total


def run(root,pilot):
    n=donor_identity(root)
    print(f"Verified explicit tail in {n} historical and calibration rows",flush=True)
    predict=prior.memory(root)
    log=part.read(prior.HERE/"decisions.csv")
    logs,metrics=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,panel=prior.portfolio.policy_bank(root,seed,stage)
            natural=panel[:,prior.REF]
            p={m:np.eye(9)[natural] for m in ("align","random_gate","random_matched","unmodified")}
            info=log.query("seed==@seed and stage==@stage").set_index(prior.portfolio.KEYS)
            active=frame.program.notna()
            for r,row in frame[active].iterrows():
                previous=info.loc[(row.world,row.day,row.member)]
                old=natural[r]
                explicit=int(old or (1+int(row.program)%8))
                menu=integers(previous.menu)
                candidate=int(previous.candidate)
                chosen=int(old)
                score=(np.nan,np.nan)
                if previous.eligible:
                    cutoff=part.late.gate.monday(np.datetime64(frame.day.min() if stage=="check" else row.day,"D"))
                    scores,_=predict(cutoff,int(row.parent),row[part.FIELDS].to_numpy(float))
                    assert candidate==min(menu,key=lambda a:scores[a])
                    assert (candidate if scores[candidate]<scores[old] else old)==previous.chosen
                    score=scores[explicit]
                    adopted=scores[candidate]<score
                    chosen=candidate if adopted else old
                    random_gate=[a if scores[a]<score else old for a in menu]
                    random_matched=menu if adopted else [old]
                    for name,labels in (("random_gate",random_gate),("random_matched",random_matched)):
                        p[name][r]=np.bincount(labels,minlength=9)/len(labels)
                if explicit==old or not previous.eligible:
                    assert chosen==previous.chosen
                p["align"][r]=np.eye(9)[chosen]
                p["unmodified"][r]=np.eye(9)[int(previous.chosen)]
                logs.append(dict(seed=seed,stage=stage,world=row.world,day=row.day,member=row.member,
                                 program=int(row.program),natural=old,explicit=explicit,eligible=previous.eligible,
                                 candidate=candidate,prior=int(previous.chosen),chosen=chosen,
                                 prior_violation=previous.old_violation,aligned_violation=score[0],
                                 prior_air=previous.old_air,aligned_air=score[1]))
            for world,case in zip(("raw","refit"),cases):
                take=frame.world==world
                key=dict(seed=seed,stage=stage,world=world)
                rows=prior.evaluate(case,{m:q[take] for m,q in p.items()},key)
                day,_,routes,paths,neutral=case
                rr=np.arange(len(day))
                canonical=1+frame[take].program.fillna(0).to_numpy(int)%8
                on=active[take].to_numpy()
                np.testing.assert_array_equal(paths[routes[0,rr[on]],rr[on]],paths[routes[canonical[on],rr[on]],rr[on]])
                for m in ("align","unmodified"):
                    selected=p[m][take].argmax(axis=1)
                    trace=paths[routes[selected,rr],rr]
                    for record in (row for row in rows if row["method"]==m):
                        delta=integrate(trace,record["end"])-integrate(neutral,record["end"])
                        np.testing.assert_allclose(delta,[record[k] for k in ("air","nh","do","mean_nh")],atol=1e-8,rtol=0)
                metrics.extend(rows)
            if pilot:
                return
    df=pd.DataFrame(metrics)
    original=part.read(prior.HERE/"metrics.csv").query("method=='neighbor'")
    cols=["air","nh","do","mean_nh","saving"]
    ids=["seed","stage","world","end"]
    actual=df.query("method=='unmodified'").set_index(ids)[cols]
    np.testing.assert_allclose(actual,original.set_index(ids).loc[actual.index,cols],atol=1e-8,rtol=0)
    pd.DataFrame(logs).to_csv(HERE/"decisions.csv",index=False)
    df.to_csv(HERE/"metrics.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
