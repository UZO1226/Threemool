"""Check target dates and threshold counts independently from the summarizer."""
import numpy as np
import pandas as pd
from carry import FITS, OUT, HERE
import os
from pathlib import Path
TABLES = Path(os.environ.get("E1169_TABLES", HERE))

def independent(path):
    nh = path[...,0]
    high_do = (path[...,2]>2)|(path[...,3]>2)|(path[...,4]>2)
    return np.stack([np.count_nonzero(nh>4,axis=-1)*15,
                     np.count_nonzero(high_do,axis=-1)*15,np.sum(nh,axis=-1)/95],axis=-1)

def main():
    tab = pd.read_csv(TABLES/"daily.csv")
    sums = pd.read_csv(TABLES/"summary.csv")
    for period in ("held","dev_raw"):
        total = {}
        for fit in FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                dates = z["day"]
                assert (np.array(dates,dtype="datetime64[D]")-z["first_day"].astype("datetime64[D]")==np.timedelta64(1,"D")).all()
                for arm in ("carry","reset"):
                    vals = independent(z[arm]).sum(axis=1)
                    total[arm] = total.get(arm,0)+vals
                truth = independent(z["truth"][:,1:])
        for j,key in enumerate(("nh_minutes","do_minutes","mean_nh")):
            data = tab[(tab.period==period)&(tab.metric==key)].set_index("day").loc[dates]
            np.testing.assert_allclose(data.observed,truth[:,j])
            for arm,values in total.items():
                np.testing.assert_allclose(data[arm],values[:,j]/(5*len(FITS)))
            for a,b in (("clock","carry"),("carry","reset")):
                contrast = (abs(data[a]-data.observed)-abs(data[b]-data.observed)).mean()
                row = sums[(sums.period==period)&(sums.metric==key)&(sums.quantity==f"{a}_minus_{b}")]
                np.testing.assert_allclose(row.point,contrast,atol=1e-12)
    print("Independent threshold counts, all 44 day pairs and contrasts verified.")

if __name__=="__main__":
    main()
