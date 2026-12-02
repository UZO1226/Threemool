"""Compare ammonia-only and oxygen-setpoint feedback with paired raw trajectories."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("pi_score",HERE.parent/"e358/report.py")
scoring=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def run(root, output=HERE, override=False):
    projects={"adaptive":"e361_oxygen_setpoint","fixed":"e361_oxygen_setpoint"}
    new_arms=tuple(projects)
    if override:
        new_arms=("continuous","approaching")
        projects.update(dict.fromkeys(new_arms,"e362_oxygen_override"))
    e=pd.read_csv(root/"e357_savings_crossings/events.csv")
    target_days=set(pd.read_csv(root/"e360_do_rollback/events.csv").day)
    assert target_days=={"2021-07-01","2021-07-15"}
    tables=([],[],[],[])
    cohorts=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                key=dict(seed=seed,stage=stage,world=world)
                cell=Path(f"s{seed}")/stage/world
                files={"both":root/"e358_bounded_ammonia_pi"/cell/"both.npz"}
                files.update({arm:root/project/cell/(arm+".npz") for arm,project in projects.items()})
                for target,rows in zip(tables,scoring.cell(root,seed,stage,world,e,arm_files=files)):
                    target.extend(rows)
                with np.load(files["both"]) as f:
                    baseline=f["trace"]
                    day=f["day"]
                is_target=np.isin(day,list(target_days))
                for arm in new_arms:
                    with np.load(files[arm]) as f:
                        trace=f["trace"]
                    for h,end in (("day",95),("total",120)):
                        delta=scoring.physical(trace,end)-scoring.physical(baseline,end)
                        parts=[]
                        for name,sel in (("two_dates",is_target),("other",~is_target)):
                            contrib=delta[sel].sum(axis=0)/len(day)
                            parts.append(contrib)
                            cohorts.append(dict(**key,arm=arm,horizon=h,group=name,paths=int(sel.sum()),
                                                **dict(zip(scoring.MEASURES,contrib))))
                        np.testing.assert_allclose(sum(parts),delta.mean(axis=0),rtol=0,atol=1e-8)
    metrics,activity,groups,response=map(pd.DataFrame,tables)
    old=pd.read_csv(HERE.parent/"e358/metrics.csv")
    joined=metrics.merge(old,on=["seed","stage","world","arm","horizon"],validate="one_to_one")
    assert len(joined)==80
    for k in (*scoring.MEASURES,"saving_pct"):
        np.testing.assert_allclose(joined[k+"_x"],joined[k+"_y"],rtol=0,atol=1e-8)
    if override:
        known=pd.read_csv(HERE/"metrics.csv")
        overlap=metrics.merge(known,on=["seed","stage","world","arm","horizon"],validate="one_to_one")
        assert len(overlap)==len(known)==160
        for k in (*scoring.MEASURES,"saving_pct"):
            np.testing.assert_allclose(overlap[k+"_x"],overlap[k+"_y"],rtol=0,atol=1e-8)
    seeds=metrics.groupby(["arm","seed","stage"])[["positive","half"]].all()
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]].merge(
        metrics.query("stage=='fit' and horizon=='total'"),on=["seed","world"],validate="one_to_many")
    for name,frame in (("metrics",metrics),("activity",activity),("groups",groups),("response",response),
                       ("date_groups",pd.DataFrame(cohorts)),("six_conditions",six)):
        frame.to_csv(output/(name+".csv"),index=False)
    seeds.to_csv(output/"by_seed.csv")
    print(metrics.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
