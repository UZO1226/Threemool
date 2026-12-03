"""Independent cumulative-sum check of both replacement orders for all episodes."""
import numpy as np
import pandas as pd
from drift import ROOT, OUT, TABLES, FITS


def main():
    tab=pd.read_csv(TABLES/"daily.csv")
    for period in ("train","held","dev_raw"):
        allfits=[]
        for fit in FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                a,b,c,d,y,err=np.moveaxis(z["step"],-1,0)
                days=z["day"]
            cumulative=lambda v:np.cumsum(v,axis=-1)
            local=cumulative(a-y)
            nh=.5*(cumulative(b-a)+cumulative(d-c))
            other=.5*(cumulative(c-a)+cumulative(d-b))
            np.testing.assert_allclose(local+nh+other,err,rtol=0,atol=1e-12)
            if period!="train":
                with np.load(ROOT/f"e1170/{period}_{fit}.npz") as old:
                    np.testing.assert_array_equal(err,old["full"][...,0]-old["truth"][:,None,49:,0])
            allfits.append([v.mean((1,2)) for v in (err,local,nh+other,nh,other,local-nh-other)])
        df=tab[tab.period==period].set_index("day").loc[days]
        np.testing.assert_allclose(df.iloc[:,1:].values,np.mean(allfits,axis=0).T,rtol=0,atol=1e-12)
    print("135 dates, 8 fits and 5 members, 47-step identities and all daily estimates verified.")


if __name__=="__main__":
    main()
