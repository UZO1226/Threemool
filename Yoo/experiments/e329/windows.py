"""Compare the observed effect of adding the six later windows to the same opening intervention."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

METRICS = ("saving_pct","nh","do","mean_nh4")


def compare(metrics):
    keys = ["seed","stage","world","horizon"]
    full, first, late = [metrics.loc[metrics.method==name].set_index(keys).sort_index()
                         for name in ("rule002","first_only","later_only")]
    pd.testing.assert_index_equal(full.index,first.index)
    pd.testing.assert_index_equal(full.index,late.index)
    result = pd.DataFrame(index=full.index)
    for col in METRICS:
        result["first_"+col] = first[col]
        result["full_"+col] = full[col]
        result["later_alone_"+col] = late[col]
        result["adding_later_"+col] = full[col]-first[col]
    result["first_pass"] = first.passed
    result["full_pass"] = full.passed
    result["later_alone_pass"] = late.passed
    result["lost_pass"] = first.passed & ~full.passed
    result["gained_pass"] = ~first.passed & full.passed
    result["first_saved"] = first.saving_pct>0
    result["less_saving_after_later"] = full.saving_pct<first.saving_pct
    result["lost_air_saving"] = result.first_saved & (full.saving_pct<=0)
    np.testing.assert_array_equal(result.first_pass.astype(int)-result.lost_pass+result.gained_pass,result.full_pass.astype(int))
    return result.reset_index()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("phase",choices=("historical","development"))
    a=p.parse_args()
    df=compare(pd.read_csv(a.directory/f"{a.phase}_metrics.csv"))
    path=a.directory/f"{a.phase}_windows.csv"
    tmp=path.with_suffix(".tmp")
    df.to_csv(tmp,index=False)
    tmp.replace(path)
    print(df.groupby("horizon")[["first_pass","full_pass","lost_pass","gained_pass","lost_air_saving"]].sum().to_string())
