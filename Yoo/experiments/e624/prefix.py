"""Locate the latest useful correction with guarded recovery available on every branch."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e623 import recovery_step as step
from e604 import omissions

PROJECT = "e624_ranked_recovery_branches"
prior = step.prior
KEY = step.phases.KEY
ID = step.phases.ID


def replay(root,seed,pilot):
    study=step.pi.HistoricalStudy(seed,root/PROJECT)
    sensor=prior.part.read(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(KEY)
    source=prior.part.read(prior.HERE/"decisions.csv").query("method=='table'").groupby(KEY)
    for stage in step.STAGES:
        for world in step.WORLDS:
            key=seed,stage,world
            (day,member,routes,paths,neutral),code,_=prior.scalar_case(root,*key)
            ix=pd.MultiIndex.from_arrays([day,member],names=ID)
            labels=source.get_group(key).set_index(ID).reindex(ix)[prior.AC].fillna(0).to_numpy(int)
            programs=sensor.get_group(key).set_index(ID).reindex(ix).program.fillna(0).to_numpy(int)
            rr=np.arange(len(day))
            ids=prior.part.late.options(programs)[rr[:,None],labels]
            masks=routes[27+ids,rr[:,None]]
            original=paths[masks,rr[:,None],:120].swapaxes(0,1)
            with np.load(root/step.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                for k,v in (("day",day),("member",member),("mask",masks[:,0]),("fixed",original[0]),("neutral",neutral[:,:120])):
                    np.testing.assert_array_equal(f[k],v)
                adjusted=[f["changed"]]
                signals=[f["signals"]]
            dest=study.out/f"{stage}_{world}.npz"
            if dest.exists():
                with np.load(dest) as f:
                    for k,v in (("original",original),("masks",masks),("labels",labels),("code",code),("day",day),
                                ("member",member),("neutral",neutral[:,:120])):
                        np.testing.assert_array_equal(f[k],v)
                    corrected,observed=f["adjusted"],f["signals"]
            else:
                for j in range(1,5):
                    match=masks[:,:j]==masks[:,j,None]
                    if match.any(axis=1).all():
                        previous=match.argmax(axis=1)
                        tr=np.stack(adjusted)[previous,rr]
                        obs=np.stack(signals)[previous,rr]
                    else:
                        tr,obs=step.simulate(study,stage,world,code,masks[:,j],True)
                    adjusted.append(tr)
                    signals.append(obs)
                corrected,observed=np.stack(adjusted),np.stack(signals)
            for j in range(5):
                step.validate(original[j],corrected[j],observed[j],original[j],code)
                for i in range(j):
                    same=masks[:,j]==masks[:,i]
                    np.testing.assert_array_equal(corrected[j,same],corrected[i,same])
                    np.testing.assert_array_equal(observed[j,same],observed[i,same])
            np.testing.assert_array_equal(corrected[0],adjusted[0])
            if not dest.exists():
                step.pi.publish(dest,day=day,member=member,code=code,masks=masks,labels=labels,neutral=neutral[:,:120],
                                original=original,adjusted=corrected,signals=observed)
            print(seed,stage,world,"verified",flush=True)
            if pilot:
                return


def report(root):
    source=prior.part.read(step.HERE/"bounds.csv").query("mode=='free'").set_index(["seed","stage","worlds"])
    top=prior.part.read(HERE.parent/"e615"/"bounds.csv").query("scope=='top4' and horizon=='original'").set_index(["seed","stage"])
    bounds,choices,metrics,checks=[],[],[],[]
    for seed in range(10,15):
        for stage in step.STAGES:
            for world in step.WORLDS:
                key=dict(seed=seed,stage=stage,world=world)
                dest=root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz"
                checks.append(f"{sha256(dest.read_bytes()).hexdigest()}  {dest.relative_to(root/PROJECT)}")
                with np.load(dest) as f:
                    day,member,code,neutral,original,adjusted=[f[k] for k in ("day","member","code","neutral","original","adjusted")]
                trace=np.concatenate((original,adjusted))
                cost=step.capacity.contributions(trace,neutral)
                rr=np.arange(len(day))
                # A candidate is interchangeable only if the complete prefix trace agrees.
                different=(original!=original[:1]).any(axis=-1)
                first=np.where(different.any(axis=2),different.argmax(axis=2),120).T
                fork=np.where(code,15+6*((code-1)//3),120)
                assert (first>=fork[:,None]).all()
                boundary=np.minimum(fork+3,120)
                changed=np.tile(first<boundary[:,None],(1,2))
                for locked in range(4):
                    matches=first>=np.minimum(fork+locked,120)[:,None]
                    for permit in (False,True):
                        allowed=np.column_stack((matches,matches & permit))
                        ids=np.where(allowed,np.arange(10),0)
                        picks,count=omissions.solve(cost[rr[:,None],ids],changed[rr[:,None],ids])
                        setting=key|dict(locked=locked,correction=permit)
                        bounds.append(setting|dict(feasible=picks is not None,min_changed=count))
                        if locked==3 and permit:
                            assert (picks is not None)==source.loc[seed,stage,world].half
                        if picks is None:
                            continue
                        pick=ids[rr,picks]
                        assert allowed[rr,pick].all() and changed[rr,pick].sum()==count
                        chosen=trace[pick,rr]
                        for end in step.phases.ENDS:
                            off=prior.integrate(neutral,end)
                            delta=prior.integrate(chosen,end)-off
                            saving=-100*delta[0]/off[0]
                            assert saving>=.5-1e-8 and (delta[1:]<=np.array([0.,0.,.05])+1e-8).all()
                            metrics.append(setting|dict(end=end,saving=saving,**dict(zip(prior.COLS,delta))))
                        choices.extend(setting|dict(day=d,member=m,rank=int(p%5),correct=int(p>=5),changed=bool(c))
                                       for d,m,p,c in zip(day,member,pick,changed[rr,pick]))
    result=pd.DataFrame(bounds)
    group=["seed","stage","world"]
    for _,g in result.groupby(group):
        pivot=g.pivot(index="locked",columns="correction",values="min_changed").fillna(np.inf)
        assert (pivot.to_numpy()[:-1]<=pivot.to_numpy()[1:]).all() and (pivot[True]<=pivot[False]).all()
    by_seed=result.groupby(["seed","stage","locked","correction"]).feasible.all().reset_index()
    original=by_seed.query("locked==0 and not correction").set_index(["seed","stage"]).feasible
    np.testing.assert_array_equal(original,top.loc[original.index,"feasible"])
    for name,data in (("bounds",result),("by_seed",by_seed),("metrics",metrics),("witness",choices)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(checks)+"\n")
    print(by_seed.groupby(["locked","correction","seed"]).feasible.all().groupby(["locked","correction"]).sum())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--seed",type=int,choices=range(10,15))
    mode.add_argument("--report",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    if args.pilot and args.seed is None:
        parser.error("--pilot requires --seed")
    if args.report:
        report(args.root)
    elif args.seed is not None:
        replay(args.root,args.seed,args.pilot)
    else:
        for seed in range(10,15):
            replay(args.root,seed,False)
        report(args.root)
