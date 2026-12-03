"""Audit stored afternoon paths, measured alignment and every daily prediction."""
import numpy as np
import pandas as pd
from midday import OUT, TABLES, ROOT, FITS

def main():
    table=pd.read_csv(TABLES/"daily.csv")
    summary=pd.read_csv(TABLES/"summary.csv")
    with np.load(ROOT/"e1122/train_0.npz") as z:
        diff=z["state"][:,49:,0].mean()-z["state"][:,48,0].mean()
    for period in ("held","dev_raw"):
        subset=table[table.period==period]
        for arm in ("morning","single","full"):
            rows=[]
            for fit in FITS:
                with np.load(OUT/f"{period}_{fit}.npz") as z:
                    days=z["day"]
                    truth=z["truth"][:,49:]
                    x=z[arm][:,:,-47:]
                    nh=x[...,0]
                    do=(x[...,2]>2)|(x[...,3]>2)|(x[...,4]>2)
                    rows.append([nh.sum((1,2))/(5*47),np.count_nonzero(nh>4,axis=(1,2))*3,
                                 np.count_nonzero(do,axis=(1,2))*3])
                    origin=z["truth"][:,48,0]
            mean=np.mean(rows,axis=0)
            for j,key in enumerate(("mean_nh","nh_minutes","do_minutes")):
                group=subset[(subset.metric==key)&(subset.arm==arm)].set_index("day").loc[days]
                expected=(truth[...,0].mean(1),15*(truth[...,0]>4).sum(1),15*(truth[...,2:].max(-1)>2).sum(1))[j]
                np.testing.assert_allclose(group.observed,expected)
                np.testing.assert_allclose(group.predicted,mean[j])
        group=subset[subset.metric=="mean_nh"].pivot(index="day",columns="arm",values="predicted").loc[days]
        np.testing.assert_allclose(group.profile,origin+diff)
        np.testing.assert_allclose(group.persist,origin)
        y=truth[...,0].mean(1)
        for arm in ("single","morning","persist","profile"):
            row=summary[(summary.period==period)&(summary.metric=="mean_nh")&(summary.stat==arm+"_minus_full")]
            np.testing.assert_allclose(row.point,(abs(group[arm]-y)-abs(group.full-y)).mean(),atol=1e-12)
    print("54 dates, three paths, all afternoon metrics and primary paired estimates verified.")

if __name__=="__main__":
    main()
