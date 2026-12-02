"""Commit one morning schedule and verify its full-day physical consequences."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from pair_fit import PROJECT, REFERENCES, VALUE, WIDTHS, WORLDS, HistoricalStudy, choose, differences, objective, publish
from matched_interventions import physical_days
from prescribe import physical_run
from profile_results import save_complete
from run_common import read_tables
from run_stopping import baseline, check_path, options

NEW = tuple(f"{ref}_{rep}" for ref in REFERENCES for rep in WIDTHS)
CONTROL = {"paired_fcsrl":VALUE, "paired_sensor":VALUE, "current_start":"e293_initial_state_scenarios"}


def morning(root, study, stage, day):
    parent = root/VALUE/f"s{study.seed}"
    key = day if stage == "fit" else "external"
    estimates = {method:[] for method in NEW}
    with np.load(parent/"plans"/stage/f"{day}.npz") as fixed, np.load(study.out/"models"/f"{key}.npz") as model:
        assert fixed["day"].item() == day and day not in model["days"]
        prior = root/"e292_calendar_coverage"/f"s{study.seed}"/"model_all_84.npz"
        with np.load(prior) as library:
            np.testing.assert_array_equal(model["days"], library["day"][library["day"] != day])
        assert stage == "fit" or (model["days"] < day).all()
        direct, volume = fixed["current_start_cost"], fixed["volume"]
        for wi, world in enumerate(WORLDS):
            with np.load(parent/"scenarios"/stage/world/f"{day}.npz") as scenario:
                assert scenario["day"].item() == day
                for label in ("opening","neighbors"):
                    np.testing.assert_array_equal(scenario[label],fixed[label])
                during = scenario["during"].mean(axis=0)
                x = differences(study.agent,scenario["terminal"])[0].mean(axis=0)
                for method in NEW:
                    beta = model[method][wi]
                    tail = np.einsum("sah,sh->sa", x[...,:beta.shape[1]], beta)
                    estimates[method].append(np.r_[0., (during+tail).ravel()])
        plan = dict(day=np.array(day), volume=volume, opening=fixed["opening"], neighbors=fixed["neighbors"])
        for method, values in estimates.items():
            cost = direct.copy()
            cost[...,0] = np.stack(values)
            assert np.isfinite(cost).all()
            np.testing.assert_array_equal(cost[:,0],0.)
            code = int(objective(cost[:,None],volume[:,None]).item())
            assert code == choose(cost[:,None],volume[:,None],[0],False)
            plan[method] = code
            plan[method+"_cost"] = cost
        for method in CONTROL:
            plan[method] = fixed[method]
        return plan


def operate(root, study, stage):
    dates = list(study.dates[stage])
    folder = study.out/"plans"/stage
    folder.mkdir(parents=True, exist_ok=True)
    plans = []
    for day in dates:
        path = folder/f"{day}.npz"
        if not path.exists():
            publish(path, **morning(root,study,stage,day))
        with np.load(path) as f:
            assert f["day"].item() == day
            plans.append(dict(f))
    tables = read_tables(root,study.seed,stage,False)
    summaries, daily = [], []
    for world, table in zip(WORLDS,tables):
        rel = Path(f"s{study.seed}")/stage/world
        base = physical_days(root/"e281_flow_memory"/rel/"baseline.npz",dates)
        base_trace = baseline(root,study.seed,stage,world)
        candidates = options(table["delta"])
        for method in (*NEW,*CONTROL):
            codes = np.array([p[method].item() for p in plans])
            repeated = np.repeat(codes,5)
            if method in NEW:
                path = physical_run(study,stage,world,method,None,repeated)
            else:
                path = root/CONTROL[method]/rel/f"{method}.npz"
            with np.load(path) as trace:
                np.testing.assert_array_equal(check_path(trace,table,base_trace,candidates),repeated)
                np.testing.assert_array_equal(trace["code"],repeated)
                np.testing.assert_array_equal(trace["initial"],np.repeat([p["opening"] for p in plans],5,axis=0))
            effects = (physical_days(path,dates)-base)*[-1,1,1,1]
            labels = dict(seed=study.seed,stage=stage,world=world,method=method)
            saved, nh, oxy, level = effects.mean(axis=0)
            pct = 100*saved/base[:,0].mean()
            summaries.append(dict(**labels, saving_pct=pct, saved_m3=saved, nh=nh, do=oxy, mean_nh4=level,
                                  strong=bool(pct>0 and nh<=0 and oxy<=0 and level<=.05),
                                  active_dates=np.count_nonzero(codes), dates=len(dates)))
            for day,code,(gain,n,o,v) in zip(dates,codes,effects):
                daily.append(dict(**labels,day=day,code=code,saved_m3=gain,nh=n,do=o,mean_nh4=v))
    summary = pd.DataFrame(summaries)
    save_complete(pd.DataFrame(daily),study.out/f"operated_{stage}.csv")
    save_complete(summary,study.out/f"physical_{stage}.csv")
    print(summary.groupby("method").strong.all().to_string(),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("stage",choices=("fit","check"))
    a=p.parse_args()
    s=HistoricalStudy(a.seed,a.root/PROJECT)
    with (s.out/".operate.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        operate(a.root,s,a.stage)
