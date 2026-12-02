"""Run the first date-excluded morning plan through the guard and check the physical effects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_terminal import HistoricalStudy, METHODS, PROJECT, WORLDS, baseline, check_path, library, options, plan, read_tables
from prescribe import DailySchedule, evaluate, park
from profile_results import save_complete


def verify(root,seed):
    study = HistoricalStudy(seed,root/PROJECT)
    model,donors = library(root,study)
    dates = study.dates["fit"]
    day = dates[0]
    planned = plan(root,study,model,donors,day,"fit")
    episodes = park.choices.old.all_episodes(dates,5)
    rows = []
    for wi,(world,table) in enumerate(zip(WORLDS,read_tables(root,seed,"fit",False))):
        original = baseline(root,seed,"fit",world)
        complete = options(table["delta"])
        target = (original["day"] == day)
        assert target.sum()==5
        np.testing.assert_array_equal(original["member"][target],np.arange(5))
        for code in sorted({planned[m] for m in METHODS}):
            # Preserve the training batch layout. Other dates run neutral solely as a numerical reference.
            codes = np.where(target,code,0)
            controller = DailySchedule("committed_scenario",None,codes)
            trace = evaluate(study,study.envs[world],episodes,"committed_scenario",None,select_profile=controller)
            np.testing.assert_array_equal(check_path(trace,table,original,complete),codes)
            np.testing.assert_array_equal(controller.initial[target],np.repeat(planned["opening"][None],5,axis=0))
            measured = complete[target,code].mean(axis=0)
            for method in METHODS:
                if planned[method] == code:
                    estimate = planned[method+"_cost"][wi,code]
                    rows.append(dict(seed=seed,day=day,world=world,method=method,code=code,
                                     predicted_saved_m3=estimate[0],measured_saved_m3=measured[0],
                                     nh_minutes=measured[1],do_minutes=measured[2],mean_nh4=measured[3]))
    result = pd.DataFrame(rows)
    assert len(result)==len(METHODS)*len(WORLDS) and not result.duplicated(["world","method"]).any()
    assert (result.groupby("method").code.nunique()==1).all()
    save_complete(result,study.out/"first_plan_validation.csv")
    print(result.to_string(index=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    a=p.parse_args()
    verify(a.root,a.seed)
