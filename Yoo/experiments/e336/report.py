"""Evaluate the four post-pulse initial states and their order-dependent differences."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["air","nh","do","mean_nh4"]


def cost(run, end):
    air, nh, do = [run[key][:,:end] for key in ("air","nh4","max_do")]
    return np.array([air.sum()*.25/len(air),15*(nh>4).sum()/len(nh),15*(do>2).sum()/len(do),nh.mean()])


def report(root):
    rows, effects = [], []
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell = Path(f"s{seed}")/stage/world
                folder = root/"e336_state_crossover"/cell
                runs = {}
                with np.load(root/"e332_bounded_cuts"/cell/"conditional.npz") as f:
                    runs["none"] = dict(f)
                for arm in ("neutral","water","air_history","both"):
                    with np.load(folder/(arm+".npz")) as f:
                        runs[arm] = dict(f)
                for horizon,end in (("day",95),("total",120)):
                    key = dict(seed=seed,stage=stage,world=world,horizon=horizon)
                    ref = cost(runs["neutral"],end)
                    values = {}
                    for arm in ("none","water","air_history","both"):
                        delta = cost(runs[arm],end)-ref
                        values[arm] = delta
                        saving = -100*delta[0]/ref[0]
                        safe = (delta[1:] <= [0,0,.05]).all()
                        rows.append(dict(**key,arm=arm,**dict(zip(METRICS,delta)),saving_pct=saving,
                                         positive=safe and saving>0,half=safe and saving>=.5))
                    plain,water,air,both = (values[k] for k in ("none","water","air_history","both"))
                    water_first,water_last = water-plain,both-air
                    air_first,air_last = air-plain,both-water
                    w,a = (water_first+water_last)/2,(air_first+air_last)/2
                    np.testing.assert_allclose(w+a,both-plain,atol=1e-10,rtol=0)
                    for j,measure in enumerate(METRICS):
                        effects.append(dict(**key,measure=measure,water_first=water_first[j],water_last=water_last[j],
                                            history_first=air_first[j],history_last=air_last[j],water=w[j],air_history=a[j],
                                            interaction=(both-water-air+plain)[j],joint=(both-plain)[j]))
    metrics=pd.DataFrame(rows)
    effects=pd.DataFrame(effects)
    expected=pd.read_csv(HERE.parent/"e335/bounds.csv").query("minutes==180 and arm=='conditional'")
    for measure in ("nh","do"):
        ids=["seed","stage","world","horizon"]
        joined=metrics.query("arm=='both'").merge(expected[expected.measure==measure],on=ids,validate="one_to_one")
        np.testing.assert_allclose(joined[measure],joined.prefix,atol=1e-10,rtol=0)
    metrics.to_csv(HERE/"metrics.csv",index=False)
    effects.to_csv(HERE/"effects.csv",index=False)
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    subset=metrics.query("stage=='fit' and horizon=='total'").merge(six,on=["seed","world"])
    subset.to_csv(HERE/"six_conditions.csv",index=False)
    print(metrics.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(subset.groupby("arm").positive.sum())
    print(effects.query("stage=='fit' and horizon=='total' and measure=='nh'").merge(six,on=["seed","world"])
          [["seed","world","water","air_history","interaction"]].round(2).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
