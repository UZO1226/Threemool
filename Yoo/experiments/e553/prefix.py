"""Bound the remaining value after following an observed 60-minute decision."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e551 import exceptions
from e552 import rollout

rp = rollout.rp
PROJECT = "e553_reached_sixty_prefix"
PORTFOLIOS = {"previous":("old","cross","first","late","new"),
              "expanded":("old","cross","first","late","new","late552","both552")}


def branches(root,case,menu,seed,stage,world):
    p = exceptions.sources(case,menu,seed,stage,world)
    d = rp.summarize(*case[:3],case[5],case[6])
    rows = np.arange(len(d.day))
    folder = root/rollout.PROJECT/f"s{seed}"
    for method,key,prior in (("late","late552","old"),("both","both552","new")):
        log = pd.read_csv(folder/"decisions.csv").query("stage==@stage and world==@world and method==@method")
        rec = log.set_index(["day","member"]).reindex(list(zip(case[0],case[1])),fill_value=0)
        label = rec.replan.to_numpy(int)
        assert rec.index.is_unique
        np.testing.assert_array_equal(label//3,rec.at60//3)
        np.testing.assert_array_equal(label//9,p[prior]//9)
        route = menu[label,rows]
        np.testing.assert_allclose(d.flow[0,route,rows]-d.flow[0,menu[0],rows],rec.delta45,rtol=0,atol=1e-8)
        raw = rp.metrics(d,d.delta[route,rows],{})
        ref = pd.read_csv(folder/"metrics.csv").query("stage==@stage and world==@world and method==@method").set_index("end")
        for v in raw:
            keys = ["saving","nh","do","mean_nh"]
            np.testing.assert_allclose([v[k] for k in keys],ref.loc[v["end"],keys].to_numpy(float),rtol=0,atol=1e-8)
        p[key] = label
    base = d.flow[0,menu[p["old"],rows],rows]
    for key,fallback in (("cross","old"),("first","old"),("new","late"),("both552","late552")):
        flow = d.flow[0,menu[p[key],rows],rows]
        p[key] = np.where(flow!=base,p[key],p[fallback])
    out = {}
    for name,sources in PORTFOLIOS.items():
        actual = np.stack([p[k] for k in sources])
        last = np.vstack([actual,*[3*(actual//3)+flag for flag in range(3)]])
        both = np.vstack([last,*[9*(actual//9)+flags for flags in range(9)]])
        for step,labels in (("whole",actual),("last",last),("both",both)):
            out[name,step] = menu[labels,rows]
    return out


def run(root,seed):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    results = []
    for stage in ("fit","check"):
        cells = [rp.available.add_direction(root,study,seed,stage,w) for w in rp.WORLDS]
        cases,menus,_ = zip(*cells)
        for a,b in zip(cases[0][:3],cases[1][:3]):
            np.testing.assert_array_equal(a,b)
        inputs = [branches(root,c,m,seed,stage,w) for c,m,w in zip(cases,menus,rp.WORLDS)]
        comparison = {}
        for name in PORTFOLIOS:
            last = np.full(2,-np.inf)
            for step in ("whole","last","both"):
                arrays = [i[name,step] for i in inputs]
                ids = range(len(arrays[0]))
                value,route = rp.first.space.selection.evaluate(cases,arrays,ids,True)
                separate = [rp.first.space.independent(c,m,ids) for c,m in zip(cases,arrays)]
                ceiling = min(v for v,_ in separate)
                if np.isfinite(ceiling):
                    routes = np.stack([r for _,r in separate],axis=1)
                    np.testing.assert_allclose(rp.first.bound.audit([(c,) for c in cases],routes,False),ceiling,rtol=0,atol=2e-7)
                curr = np.array([value,ceiling])
                assert value<=ceiling+2e-7 and np.all(curr+2e-7>=last)
                if name=="expanded":
                    assert np.all(curr+2e-7>=comparison["previous",step])
                comparison[name,step] = last = curr
                for scope,v in zip(("shared","independent"),curr):
                    results.append(dict(seed=seed,stage=stage,portfolio=name,step=step,scope=scope,
                                        water=np.isfinite(v),saving=v if np.isfinite(v) else np.nan,half=v>=.5-1e-8))
        print(seed,stage,"endpoints, source checks and nested bounds verified",flush=True)
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(dest/"bounds.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/"bounds.csv") for s in range(10,15)])
        d.to_csv(HERE/"bounds.csv",index=False)
        d.pivot(index=["scope","portfolio","step","seed"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
