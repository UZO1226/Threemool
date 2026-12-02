"""Summarize completed physical runs and compare each operated date to its saved morning decision."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_terminal import METHODS, PROJECT, SOURCES, STAGES, WORLDS
from profile_results import save_complete, stage_results
from verify_physical import physical
from matched_interventions import summarize as matched_interventions


def summarize_stage(root, seed, stage):
    folder = root/PROJECT/f"s{seed}"
    rows, days = [], []
    for wi,world in enumerate(WORLDS):
        metrics, daily = stage_results(root,seed,stage,world,SOURCES)
        rel = Path(f"s{seed}")/stage/world
        base_keys,base = physical(root/"e281_flow_memory"/rel/"baseline.npz",stage)
        for row,frame in zip(metrics,daily):
            method = row["method"]
            path = root/SOURCES[method]/rel/f"{method}.npz"
            keys,observed = physical(path,stage)
            pd.testing.assert_index_equal(keys,base_keys)
            np.testing.assert_allclose([row[k] for k in ("air","nh","do","mean_nh4")],
                                       observed-base,rtol=0,atol=1e-9)
            np.testing.assert_allclose(row["saving_pct"],100*(1-observed[0]/base[0]),rtol=0,atol=1e-9)
            active, differences = 0, {m:0 for m in METHODS}
            with np.load(path) as run:
                for day in frame.itertuples(index=False):
                    with np.load(folder/"plans"/stage/f"{day.day}.npz") as planned:
                        code = int(planned[method])
                        take = run["day"] == day.day
                        assert take.sum() == 5
                        np.testing.assert_array_equal(run["code"][take],np.full(5,code))
                        assert code==0 or (planned[method+"_cost"][:,code,1:]<=[0,0,.05]).all()
                        for other in METHODS:
                            differences[other] += int(code != int(planned[other]))
                        active += int(code!=0)
                        days.append(dict(seed=seed,stage=stage,world=world,method=method,day=day.day,
                                         code=code,predicted_saved_m3=planned[method+"_cost"][wi,code,0],
                                         measured_saved_m3=-day.air,nh=day.nh,do=day.do,mean_nh4=day.mean_nh4))
            rows.append(dict(**{k:row[k] for k in ("seed","stage","world","method","saving_pct","nh","do","mean_nh4","strong")},
                             saved_m3=-row["air"],active_dates=active,dates=len(frame),
                             **{f"different_{m}":v for m,v in differences.items()}))
    summary = pd.DataFrame(rows)
    detail = pd.DataFrame(days)
    assert len(summary)==len(WORLDS)*len(METHODS)
    assert not detail.duplicated(["world","method","day"]).any()
    assert (detail.groupby(["method","day"]).code.nunique()==1).all()
    save_complete(summary,folder/f"physical_{stage}.csv")
    save_complete(detail,folder/f"operated_{stage}.csv")
    if stage in ("fit","check"):
        frequencies,same_dates = matched_interventions(root,seed,stage)
        save_complete(frequencies,folder/f"matched_days_{stage}.csv")
        save_complete(same_dates,folder/f"same_dates_{stage}.csv")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("stage",choices=STAGES)
    a=p.parse_args()
    summarize_stage(a.root,a.seed,a.stage)
