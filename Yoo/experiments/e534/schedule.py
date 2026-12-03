"""Separate exact timing values from optimal period allocation and final-command selection."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e528 import stages
from e530 import last

bound=stages.bound
PROJECT="e534_timing_information"
OPTIONS={"presolve":False,"mip_abs_gap":0.,"primal_feasibility_tolerance":1e-9,"mip_feasibility_tolerance":1e-9}


def run(root,seed):
    folder=f"s{seed}"
    ref=root/last.PROJECT/folder
    src=root/"e533_act_wait_forecasts"/folder
    orig=pd.read_csv(ref/"decisions.csv").query("method=='one'")
    prev=pd.read_csv(HERE.parent/"e532"/"bounds.csv").query("method=='one' and mode=='free' and seed==@seed").set_index("stage")
    wide=pd.read_csv(HERE.parent/"e529"/"bounds.csv").query("gate=='actual' and mode=='one' and seed==@seed")
    actual_metrics=pd.read_csv(ref/"metrics.csv").query("method=='one'")
    stats,witness=[],[]
    for stage in ("fit","check"):
        cases,_,allowed,_,_=stages.enumerate_sets.prepare(root,seed,stage)
        arms,real,greedy,defaults=[],[],[],[]
        for w,world in enumerate(bound.edit.WORLDS):
            case=cases[w]
            day,member,code=case[:3]
            r=np.arange(len(day))
            name=f"{stage}_{world}"
            masks=np.array([stages.read(src,name,m,case) for m in ("wait","act")])
            at60=stages.read(ref,name,"baseline",case)
            act=stages.read(ref,name,"one",case)
            active=np.flatnonzero(code)
            log=orig.query("stage==@stage and world==@world").set_index(["day","member"]).loc[list(zip(day[active],member[active]))]
            took=np.zeros(len(day),int)
            took[active]=(log.at60%8!=at60[active]%8).astype(int)
            np.testing.assert_array_equal(masks[took,r],act)
            np.testing.assert_array_equal(masks[0]%8,at60%8)
            assert np.isin(masks[1]^at60,[0,4,8]).all()
            # If no timing alternative exists the two forced paths coincide.
            assert np.all((masks[1]==masks[0]) | ((masks[1]^at60)==4))
            parts=last.fb.planner.contrast.physical(case[5][masks,r])
            neutral=last.fb.planner.contrast.physical(case[6])
            cost=parts-neutral[None]
            cost[...,0]*=100/neutral[None,...,0]
            score=(cost-last.fb.prior.effect.stable.LIMIT)/last.fb.prior.effect.stable.UNIT
            v,a=last.fb.prior.direct.scores(score)
            prefer=(v[1]<v[0]) | ((v[1]==v[0])&(a[1]<a[0]))
            arms.append(masks)
            real.append(took)
            greedy.append(prefer.astype(int))
            defaults.append(at60)
        vals={}
        for rule in ("actual","local_truth","shared","separate"):
            for free in (False,True):
                if rule=="local_truth" and free:
                    continue
                menus=[]
                for r in range(len(day)):
                    if rule in ("actual","local_truth"):
                        g=real if rule=="actual" else greedy
                        pairs=[(g[0][r],g[1][r])]
                    else:
                        pairs=list(product((0,1),repeat=2)) if rule=="separate" else [(0,0),(1,1)]
                    cand=set()
                    for pair in pairs:
                        selections=[]
                        for w,h in enumerate(pair):
                            m=arms[w][h,r]
                            if free and (m%8==defaults[w][r]%8):
                                opts=allowed[w][r]
                                selections.append(opts[opts%8==defaults[w][r]%8])
                            else:
                                selections.append([m])
                        cand.update(product(*selections))
                    menus.append(sorted(cand))
                row=np.repeat(np.arange(len(day)),[len(k) for k in menus])
                mm=np.array([pair for menu in menus for pair in menu])
                effects=np.concatenate([c[4][row,mm[:,w]] for w,c in enumerate(cases)],axis=1)
                pick,value=bound.optimize(day,row,effects,False,solver_options=OPTIONS)
                if pick is not None:
                    m=mm[pick]
                    check=bound.audit([(c,) for c in cases],m,False)
                    np.testing.assert_allclose(check,value,atol=2e-7,rtol=0)
                    witness.extend(dict(seed=seed,stage=stage,rule=rule,free=free,day=d,member=j,raw=a,refit=b)
                                   for d,j,(a,b) in zip(day,member,m))
                vals[rule,free]=value
                stats.append(dict(seed=seed,stage=stage,rule=rule,free=free,water=pick is not None,
                                  saving=value if pick is not None else np.nan,half=value>=.5-1e-8))
        old=actual_metrics.query("stage==@stage")
        checks=[(vals["actual",False],old.safe.all(),old.saving_pct.min()),
                (vals["actual",True],prev.loc[stage].water,prev.loc[stage].saving)]
        broad=wide.query("stage==@stage")
        checks.append((vals["separate",True],broad.water.all(),broad.saving.min()))
        for value,feasible,expected in checks:
            assert np.isfinite(value)==feasible
            if feasible:
                np.testing.assert_allclose(value,expected,atol=2e-7,rtol=0)
        assert vals["local_truth",False]<=vals["separate",False]+2e-7
        for free in (False,True):
            assert max(vals["actual",free],vals["shared",free])<=vals["separate",free]+2e-7
        for rule in ("actual","shared","separate"):
            assert vals[rule,False]<=vals[rule,True]+2e-7
    dest=root/PROJECT/folder
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(stats).to_csv(dest/"bounds.csv",index=False)
    pd.DataFrame(witness,columns=["seed","stage","rule","free","day","member","raw","refit"]).to_csv(dest/"witness.csv",index=False)
    print(seed,"both timing arms, local decisions, three external bounds and optimal routes checked",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is None:
        for name in ("bounds","witness"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.pivot(index=["seed","rule","free"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
    else:
        run(a.root,a.seed)
