"""Audit the fixed cutoffs, individual commands and paired intervals using raw logged windows."""
import json
import sys

import numpy as np
import pandas as pd

from alarm import HERE, METHODS, OUT, TABLES, support
sys.path.insert(0,str(HERE.parent/"e1203"))
from verify_forecast import observed_rows


def main():
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    banned = set(split["val"]+split["test"])
    for i in (21,49,77,105,133,161):
        banned.update(split["train"][i:i+7])
    perf = pd.read_csv(TABLES/"performance.csv").set_index(["period","method"],verify_integrity=True)
    comp = pd.read_csv(TABLES/"comparison.csv").set_index("baseline",verify_integrity=True)
    assert len(perf)==6 and len(comp)==2
    with np.load(OUT/"alarms.npz") as z:
        for p in (108,148):
            days = [d for d in split["train"][p:p+40] if d not in banned]
            np.testing.assert_array_equal(z[f"d{p}_days"],days)
            records = observed_rows(days)
            do = records[:,:,2:5].max(-1)
            t = np.arange(4,89,4)
            keep = np.stack([(do[:,k-3:k+1]<=2).all(1) for k in t],axis=1)
            label = np.stack([(do[:,k+1:k+5]>2).any(1) for k in t],axis=1)
            np.testing.assert_array_equal(z[f"d{p}_eligible"],keep)
            np.testing.assert_array_equal(z[f"d{p}_event"],label)
            with np.load(support.ROOT/f"e1203/d{p}_fit108.npz") as source:
                reg = source["pred"][:,:,:,1].sum(0)/5
            scores = np.stack([reg,do[:,t].astype(np.float32),
                               9000*(records[:,t-1,-1]/9000).astype(np.float32).astype(float)],axis=-1)
            np.testing.assert_allclose(z[f"d{p}_scores"],scores,atol=2e-7,rtol=0)
            if p==108:
                controls = scores[keep & ~label]
                cap = len(controls)//10
                thresholds = np.array([np.partition(v,len(v)-1-cap)[len(v)-1-cap] for v in controls.T])
                assert ((controls>thresholds).sum(0)<=cap).all() and ((controls>=thresholds).sum(0)>cap).all()
                np.testing.assert_allclose(thresholds,z["thresholds"],rtol=0,atol=1e-10)
            flags = scores>thresholds
            np.testing.assert_array_equal(z[f"d{p}_alarm"],flags)
            n = len(days)
            daily = np.zeros((n,3,4),int)
            for i in range(n):
                for k in np.flatnonzero(keep[i]):
                    for j in range(3):
                        cell = (0 if label[i,k] else 1)+(0 if flags[i,k,j] else 2)
                        daily[i,j,cell]+=1
            np.testing.assert_array_equal(daily,z[f"d{p}_daily"])
            print(p,"eligible",keep.sum(),"positive days",(keep & label).any(1).sum())
            for j,name in enumerate(METHODS):
                tp,fp,fn,tn = daily[:,j].sum(0)
                pos = scores[:,:,j][keep & label]
                neg = scores[:,:,j][keep & ~label]
                pairs = pos[:,None]-neg
                auc = ((pairs>0).sum()+.5*(pairs==0).sum())/pairs.size
                np.testing.assert_allclose(perf.loc[p,name],
                    [thresholds[j],tp,fp,fn,tn,tp/(tp+fn),fp/(fp+tn),tp/(tp+fp),auc],atol=1e-8)
        offsets = (np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
        span = offsets[-1]+1
        rng = np.random.default_rng(1121)
        draws = []
        for j in range(400):
            counts = daily.sum(0)
            if j:
                start = rng.integers(span,size=(span+3)//4)
                chosen = [(s+k)%span for s in start for k in range(4)][:span]
                mult = np.bincount(chosen,minlength=span)[offsets]
                counts = np.sum(daily*mult[:,None,None],axis=0)
            with np.errstate(invalid="ignore"):
                rates = counts[:,:2]/(counts[:,:2]+counts[:,2:])
            draws.append(100*(rates[0]-rates[1:]))
        for i in range(2):
            change = np.array(draws)[:,i]
            lo,hi = np.nanquantile(change[1:],[.025,.975],axis=0)
            valid = np.isfinite(change[1:]).sum(0)
            row = comp.loc[METHODS[i+1]]
            np.testing.assert_allclose(row.iloc[:-1].astype(float),[*change[0],*lo,*hi,*valid],atol=1e-8)
            assert row.passed==bool(lo[0]>0 and hi[1]<=0)
            print(METHODS[i+1],"positive windows hit only by regressor or only by baseline",
                  (keep & label & flags[:,:,0] & ~flags[:,:,i+1]).sum(),
                  (keep & label & ~flags[:,:,0] & flags[:,:,i+1]).sum())
    print("Verified 62 dates, raw eligibility and labels, calibration ties, six confusion matrices and AUCs, two paired comparisons and all 399 resamples.")
if __name__=="__main__":
    main()
