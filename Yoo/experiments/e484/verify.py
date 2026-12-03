"""Verify achieved metrics and independently align all five influent readings to the raw clock."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("trajectory_audit",HERE.parent/"e449"/"verify.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
RAW=Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")


def verify(root):
    audit.check(root,HERE,"e484_guarded_three_hour_cost",("quarter_hour","one_hour","three_hours"))
    seen=pd.read_csv(HERE/"readings.csv")
    chemistry=["S_NH","S_ND","X_ND","S_S","X_S"]
    original=pd.read_csv(RAW/"train_val_test_dynamic_influent.csv",sep="\t",skiprows=[1],usecols=["Time",*chemistry])
    clock=pd.read_csv(RAW/"train_val_test_online_dataset.csv",sep="\t",usecols=["DATETIME"],parse_dates=["DATETIME"])
    clock["t"]=np.arange(len(clock))*15/1440
    timed=pd.merge_asof(clock,original,left_on="t",right_on="Time",direction="backward").set_index("DATETIME")
    keys=pd.read_csv(HERE.parent/"e478"/"timing.csv").drop_duplicates(["seed","day","step"])
    joined=keys.merge(seen,on=["seed","day","step"],validate="one_to_one")
    assert len(joined)==len(keys)==len(seen)
    expected=timed.loc[pd.to_datetime(joined.day)+pd.to_timedelta(12+joined.step*15,unit="min")]
    np.testing.assert_allclose(expected[["t","Time",*chemistry]],joined[["grid","source_time",*chemistry]],atol=1e-10,rtol=0)
    np.testing.assert_allclose(joined.current,joined.S_NH,rtol=0,atol=1e-10)
    differences=[]
    for stage,g in joined.groupby("stage"):
        for column in chemistry:
            old=np.interp(g.grid,original.Time,original[column])
            diff=np.abs(old-g[column].to_numpy())
            differences.append(dict(stage=stage,chemical=column,dates_and_seeds=len(g),
                                    changed=int((diff>1e-6).sum()),largest_difference=diff.max()))
    pd.DataFrame(differences).to_csv(HERE/"input_changes.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
