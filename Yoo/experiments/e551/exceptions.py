"""Bound sparse first-dose exceptions with observed and perfect-information continuations."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e548 import edits
from e550 import regret

rp=regret.rp
PROJECT="e551_sparse_first_exceptions"
GROUPS={"base":("old",),"pair":("old","new"),"same":("old","new","same"),
        "cross":("old","new","cross"),"four":("old","new","same","cross")}


def sources(case,menu,seed,stage,world):
    rows=np.arange(len(case[0]))
    keys=list(zip(case[0],case[1]))
    step=np.where(case[2],15+6*((case[2]-1)//3),0)
    paths={}
    for source,exp,method in (("old","e545",None),("first","e550","first"),("late","e550","late"),
                              ("new","e550","both"),("same","e547","same"),("cross","e547","cross")):
        t=pd.read_csv(HERE.parent/exp/"decisions.csv")
        t=t.query("seed==@seed and stage==@stage and world==@world")
        if method:
            t=t[t.method==method]
        assert len(t)==len(t.set_index(["day","member"]).index.unique())
        log=t.set_index(["day","member"]).reindex(keys,fill_value=0)
        act=log.replan.to_numpy(int)
        np.testing.assert_array_equal(act//9,log.plan.to_numpy(int)//9)
        tr=case[5][menu[act,rows],rows]
        np.testing.assert_allclose(tr[rows,step,0]-case[5][menu[0],rows,step,0],log.delta45,atol=1e-8,rtol=0)
        ms=pd.read_csv(HERE.parent/exp/"metrics.csv")
        ref=ms.query("seed==@seed and stage==@stage and world==@world")
        ref=ref[ref.method==(method or "replan")].set_index("end")
        for end in (95,120):
            off=rp.first.measure(case[6][:,:end])
            avg=(rp.first.measure(tr[:,:end])-off).mean(0)
            np.testing.assert_allclose(np.r_[-100*avg[0]/off[:,0].mean(),avg[1:]],
                ref.loc[end,["saving","nh","do","mean_nh"]].to_numpy(float),rtol=0,atol=1e-8)
        paths[source]=act
    np.testing.assert_array_equal(paths["first"]//9,paths["new"]//9)
    np.testing.assert_array_equal(paths["old"]//9,paths["late"]//9)
    return paths


def limited(case,menu,paths,names,tail):
    rows=np.arange(len(case[0]))
    t=np.where(case[2],15+6*((case[2]-1)//3),0)
    base=case[5][menu[paths["old"],rows],rows,t,0]
    arms=[]
    for name in names:
        candidate=paths[name]
        flow=case[5][menu[candidate,rows],rows,t,0]
        allow=flow!=base
        if tail=="free":
            arm=np.where(allow,candidate,paths["old"])//9
            block=menu[9*arm+np.arange(9)[:,None],rows]
        else:
            trained=np.where(allow,paths["first"] if name=="new" else candidate,paths["old"])
            if tail in ("new_rule","either"):
                assert name in ("old","new")
                alternative=np.where(allow,paths["new"],paths["late"])
            if tail=="either":
                # One common suffix index selects one entire reached-state policy.
                options=[trained,alternative]
            else:
                options=[trained if tail=="old_rule" else alternative]
            block=np.stack([menu[options[i%len(options)],rows] for i in range(9)])
        arms.append(block)
    while len(arms)<4:
        arms.append(arms[0])
    return np.vstack(arms)


def run(root,seed):
    study=rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    records,witness=[],[]
    for stage in ("fit","check"):
        cells=[rp.available.add_direction(root,study,seed,stage,w) for w in rp.WORLDS]
        cases,menus,_=zip(*cells)
        for a,b in zip(cases[0][:3],cases[1][:3]):
            np.testing.assert_array_equal(a,b)
        plans=[sources(c,m,seed,stage,w) for c,m,w in zip(cases,menus,rp.WORLDS)]
        previous={}
        for group,names in GROUPS.items():
            for tail in ("free","old_rule","new_rule","either"):
                if tail in ("new_rule","either") and group not in ("pair","base"):
                    continue
                restricted=[limited(c,m,p,names,tail) for c,m,p in zip(cases,menus,plans)]
                n=len(cases[0][0])
                problem=edits.Allocation(cases,restricted,np.zeros((2,n),int))
                k,pick=problem.solve(problem.physical)
                independent=[]
                for w,(c,m) in enumerate(zip(cases,restricted)):
                    val,route=rp.first.space.independent(c,m,range(len(m)))
                    if route is not None:
                        np.testing.assert_allclose(rp.first.bound.audit([(c,)],route[:,None],False),val,atol=2e-7,rtol=0)
                    independent.append(val)
                key=dict(seed=seed,stage=stage,group=group,tail=tail)
                value=np.inf if k is None else k
                separate=min(independent)
                if k is not None:
                    assert separate>=.5-1e-8
                    savings=rp.first.bound.audit([(c,) for c in cases],problem.route[pick],False)
                    for r,i in enumerate(pick):
                        if problem.physical[i]:
                            delta=[c[5][problem.route[i,w],r,problem.step[r],0]-problem.base[r,w] for w,c in enumerate(cases)]
                            witness.append(dict(**key,day=cases[0][0][r],member=cases[0][1][r],
                                                source=names[problem.arm[i]],raw_change=delta[0],refit_change=delta[1]))
                else:
                    savings=np.nan
                records.append(dict(**key,half=k is not None,minimum=k,saving_witness=savings,
                                    independent_half=separate>=.5-1e-8,independent_saving=separate if np.isfinite(separate) else np.nan))
                previous[group,tail]=value
                if group!="base":
                    assert value<=previous["base",tail]
                if group in ("same","cross","four"):
                    assert value<=previous["pair",tail]
                if tail=="either":
                    assert value<=min(previous[group,"old_rule"],previous[group,"new_rule"])
        print(seed,stage,"six source policies, common assignments and independent upper bounds verified",flush=True)
    dest=root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(dest/"bounds.csv",index=False)
    cols=["seed","stage","group","tail","day","member","source","raw_change","refit_change"]
    pd.DataFrame(witness,columns=cols).to_csv(dest/"witness.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","witness"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.pivot(index=["seed","group","tail"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
