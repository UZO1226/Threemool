"""Recompute the signed afternoon rise and full-day factual burdens."""
import json
import numpy as np
from scipy.stats import spearmanr
from midday import ROOT, OUT, FITS

def main():
    prefix=json.loads((ROOT/"e139/main/prefix108/prepared/manifest.json").read_text())
    for period in ("train","held","dev_raw"):
        with np.load(ROOT/f"e1122/{period}_0.npz") as z:
            dates=z["day"]
            x=z["state"]; h=x[:,49:,0]; origin=x[:,48,0]
            pred=z["free"][:,:,48:95].mean(1)
            six=z["recorded"][:,list(z["start"]).index(48)].mean(1)
            print(period,len(set(dates)&set(prefix["train"])),"dates in 108, reference afternoon bias, 6h bias, air, DO, rise",
                  (pred-h).mean(),(six-h[:,:24]).mean(),z["zone"][:,48:].sum(-1).mean(),
                  x[:,49:,2:].max(-1).mean(),(h.mean(1)-origin).mean())
            if period=="train":
                clock=x[:,1:,0].mean()
                continue
        predicted=[]; daily=[]
        for fit in FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                np.testing.assert_array_equal(dates,z["day"])
                np.testing.assert_array_equal(x,z["truth"])
                predicted.append(z["full"][...,0].mean((1,2)))
                v=z["morning"]
                daily.append([v[...,0].mean((1,2)),(v[...,0]>4).sum(-1).mean(1)*15,
                              (v[...,2:].max(-1)>2).sum(-1).mean(1)*15])
        rise=np.mean(predicted,axis=0)-origin
        truth=h.mean(1)-origin
        v=x[:,1:]
        actual=np.stack([v[...,0].mean(1),(v[...,0]>4).sum(1)*15,(v[...,2:].max(-1)>2).sum(1)*15])
        day=np.mean(daily,axis=0)
        print(period,"rise, measured rise, rank",rise.mean(),truth.mean(),spearmanr(rise,truth).statistic)
        print("day actual and prediction",actual.mean(1),day.mean(1),"NH rank",spearmanr(actual[0],day[0]).statistic,
              "clock MAE",abs(actual[0]-clock).mean())
if __name__=="__main__":
    main()
