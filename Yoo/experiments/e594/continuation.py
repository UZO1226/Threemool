"""Measure attainable downstream performance conditional on the sensor-selected first flow."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e593 import gate

early = gate.stump.early
PROJECT = "e594_frozen_first_flow"


def cases_by_method(root,seed,stage,world,base,correction):
    day,member,routes,paths,off = early.expanded_case(root,seed,stage,world)
    rr = np.arange(len(day))
    keys = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
    old = base.set_index(["day","member"]).reindex(keys).program.fillna(0).to_numpy(int)
    log = correction.set_index(["day","member"]).reindex(keys)
    supported = log.program.notna().to_numpy()
    alternative = np.where(supported,log.alternative.fillna(0).to_numpy(int),old)
    signals = {col:log[col].eq(True).to_numpy() for col in ("constant","sensor")}
    signals["keep"] = np.zeros(len(rr),bool)
    ranks = list(range(1,5))
    for shift in ranks:
        rotated = signals["sensor"].copy()
        for d in np.unique(day):
            rows = rr[(day==d)&supported]
            rows = rows[np.argsort(member[rows])]
            rotated[rows] = np.roll(signals["sensor"][rows],shift)
            assert rotated[rows].sum() == signals["sensor"][rows].sum()
        signals[f"shift{shift}"] = rotated
    routes = routes[27:]
    with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as data:
        code = data["code"]
    t = np.where(code,14+6*((code-1)//3),0)
    cases = {}
    for method,signal in signals.items():
        fixed = np.where(signal,alternative,old)
        labels = np.vstack([fixed,*[8*(fixed//8)+j for j in range(8)]])
        masks = routes[labels,rr]
        flows = paths[masks,rr,t,0]
        assert (flows==flows[0]).all()
        np.testing.assert_array_equal(flows[0]!=paths[routes[old,rr],rr,t,0],signal)
        cases[method] = day,member,masks,paths,off
    return cases


def run(root,seed,pilot):
    base = pd.read_csv(gate.stump.HERE/"decisions.csv").query("seed==@seed and method=='free_tree'")
    correction = pd.read_csv(gate.HERE/"decisions.csv").query("seed==@seed")
    ref = pd.read_csv(HERE.parent/"e592"/"bounds.csv").query("seed==@seed and scope=='later'").set_index(["stage","horizon"])
    bounds,metrics,choices = [],[],[]
    for stage in ("fit","check"):
        tables = [cases_by_method(root,seed,stage,world,base.query("stage==@stage and world==@world"),
                                  correction.query("stage==@stage and world==@world")) for world in gate.tree.dose.pi.WORLDS]
        for method in tables[0]:
            cases = [table[method] for table in tables]
            day,member = cases[0][:2]
            for horizon in ("original","long"):
                key = dict(seed=seed,stage=stage,method=method,horizon=horizon)
                effects = np.concatenate([early.evening.effects(case,horizon) for case in cases],axis=2)
                ids,best = early.evening.period.optimize(effects,np.ones(effects.shape[:2],bool))
                if method=="keep":
                    previous = ref.loc[stage,horizon]
                    assert (ids is not None)==previous.water
                    if previous.water:
                        np.testing.assert_allclose(best,previous.saving,atol=2e-7,rtol=0)
                bounds.append(dict(**key,water=ids is not None,half=best>=.5-1e-8,saving=best if ids is not None else np.nan))
                if ids is not None:
                    rows = early.evening.audit(cases,ids,horizon,key)
                    np.testing.assert_allclose(best,min(r["saving"] for r in rows),atol=2e-7,rtol=0)
                    assert all(r["water"] for r in rows)
                    metrics.extend(rows)
                    choices.extend(dict(**key,day=d,member=m,tail=t) for d,m,t in zip(day,member,ids))
        if pilot:
            return
    out = root/PROJECT/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    for name,data in (("bounds",bounds),("metrics",metrics),("choices",choices)):
        pd.DataFrame(data).to_csv(out/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics","choices"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv",float_precision="round_trip") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
