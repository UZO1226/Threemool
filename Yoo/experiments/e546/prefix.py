"""Bound the remaining decisions after the learned controller's actual prefixes."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e544 import available

first = available.first
PROJECT = "e546_learned_prefix_bounds"


def run(root,seed):
    study = first.pi.HistoricalStudy(seed,root/first.PROJECT)
    full = pd.read_csv(HERE.parent/"e544"/"individual.csv").query("seed==@seed and mode=='added'").set_index(["stage","world"])
    live = pd.read_csv(HERE.parent/"e545"/"metrics.csv").query("seed==@seed and method=='replan'")
    source = pd.read_csv(root/"e545_guarded_replanning"/f"s{seed}"/"decisions.csv")
    records,witness = [],[]
    for stage in ("fit","check"):
        for world in first.bound.edit.WORLDS:
            case,menus,_ = available.add_direction(root,study,seed,stage,world)
            day,member = case[:2]
            rows = np.arange(len(day))
            log = source.query("stage==@stage and world==@world").set_index(["day","member"])
            state = first.dose.program(root,f"s{seed}",stage,world)[4]
            active = state["neighbors"]>0
            keys = list(zip(day[active],member[active]))
            assert set(keys)==set(log.index) and log.index.is_unique
            chosen = np.zeros(len(day),int)
            chosen[active] = log.loc[keys,"replan"]
            actual = menus[chosen,rows]
            ref = live.query("stage==@stage and world==@world").set_index("end")
            for end in (95,120):
                off = first.measure(case[6][:,:end])
                diff = (first.measure(case[5][actual,rows,:end])-off).mean(0)
                np.testing.assert_allclose(np.r_[-100*diff[0]/off[:,0].mean(),diff[1:]],
                    ref.loc[end,["saving","nh","do","mean_nh"]].to_numpy(float),rtol=0,atol=1e-8)
            previous = -np.inf
            for limit,width in (("deployed",1),("after60",3),("after45",9),("all",36)):
                ids = (chosen//width)*width+np.arange(width)[:,None]
                local = menus[ids,rows]
                if limit in ("after45","after60"):
                    t = np.where(case[2],15+6*((case[2]-1)//3),120)+(1 if limit=="after45" else 2)
                    before = np.arange(120)[None,:]<t[:,None]
                    for m in local:
                        np.testing.assert_array_equal(case[5][m,rows][before],case[5][actual,rows][before])
                v,route = first.space.independent(case,local,np.arange(width))
                assert previous<=v+2e-7
                previous = v
                key = dict(seed=seed,stage=stage,world=world,limit=limit)
                record = dict(**key,water=route is not None,saving=v if route is not None else np.nan,half=v>=.5-1e-8)
                if route is not None:
                    details = first.ceiling.details(case,route)
                    np.testing.assert_allclose(v,min(details["pct_day"],details["pct_total"]),rtol=0,atol=2e-7)
                    np.testing.assert_allclose(first.bound.audit([(case,)],route[:,None],False),v,rtol=0,atol=2e-7)
                    record.update(details)
                    witness.extend(dict(**key,day=d,member=j,route=a) for d,j,a in zip(day,member,route))
                if limit=="deployed":
                    assert record["water"]==ref.water.all()
                    if record["water"]:
                        np.testing.assert_allclose(v,ref.saving.min(),rtol=0,atol=2e-7)
                if limit=="all":
                    old = full.loc[stage,world]
                    assert old.water==record["water"]
                    if old.water:
                        np.testing.assert_allclose(v,min(old.pct_day,old.pct_total),rtol=0,atol=2e-7)
                records.append(record)
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(dest/"bounds.csv",index=False)
    pd.DataFrame(witness).to_csv(dest/"witness.csv",index=False)
    print(seed,"deployed flows, prefix feasibility, physical totals and independent upper bounds verified",flush=True)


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
                d.groupby(["seed","limit","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
