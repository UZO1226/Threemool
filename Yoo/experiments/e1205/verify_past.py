"""Rebuild rolling cutoffs by revealing labeled windows only after each simulated day."""
from collections import deque
from datetime import date,timedelta

import numpy as np
import pandas as pd
from rolling import METHODS, OUT, TABLES, support


def main():
    table = pd.read_csv(TABLES/"performance.csv").set_index(["method","mode"],verify_integrity=True)
    comp = pd.read_csv(TABLES/"changes.csv").set_index("method",verify_integrity=True)
    assert (len(table),len(comp))==(6,3)
    past = deque()
    all_counts=[]
    with np.load(support.ROOT/"e1204/alarms.npz") as src,np.load(OUT/"daily.npz") as saved:
        for p in (108,148):
            dates,scores,event,eligible = (src[f"d{p}_{k}"] for k in ("days","scores","event","eligible"))
            for i,day in enumerate(dates):
                current = date.fromisoformat(day)
                while past and past[0][0] < current-timedelta(days=14):
                    past.popleft()
                if p==148:
                    assert all(d<current for d,_ in past)
                    neg = [v for _,block in past for v in block]
                    n = len(neg)
                    cut = np.array([sorted(v[j] for v in neg)[n-1-n//10] for j in range(3)]) if n else src["thresholds"]
                    np.testing.assert_equal(saved["days"][i],day)
                    np.testing.assert_equal(saved["thresholds"][i],cut)
                    np.testing.assert_equal(saved["history"][i],[len(past),n])
                    flags = scores[i]>cut
                    np.testing.assert_array_equal(saved["flags"][i],flags)
                    counts = np.zeros((2,3,4),int)
                    for t in np.flatnonzero(eligible[i]):
                        for j in range(3):
                            for k,flag in enumerate((scores[i,t,j]>src["thresholds"][j],flags[t,j])):
                                cat = (0 if event[i,t] else 1)+(0 if flag else 2)
                                counts[k,j,cat]+=1
                    all_counts.append(counts)
                past.append((current,scores[i][eligible[i]&~event[i]]))
        daily=np.stack(all_counts)
        np.testing.assert_array_equal(saved["daily"],daily.swapaxes(0,1))
        incident = event & eligible
        reg = saved["flags"][:,:,0]
        air = saved["flags"][:,:,2]
        print("incident windows only regressor / only air / both",
              (incident & reg & ~air).sum(),(incident & air & ~reg).sum(),(incident & reg & air).sum())
    counts=daily.sum(0)
    for k,mode in enumerate(("fixed","rolling")):
        for j,method in enumerate(METHODS):
            tp,fp,fn,tn = counts[k,j]
            np.testing.assert_allclose(table.loc[method,mode],
                                      [tp,fp,fn,tn,tp/(tp+fn),fp/(fp+tn),tp/(tp+fp)],atol=1e-8)
    offsets=(dates.astype("datetime64[D]")-np.datetime64(dates[0])).astype(int)
    span=offsets[-1]+1
    rng=np.random.default_rng(1121)
    estimates=[]
    for ix in range(400):
        sub=counts
        if ix:
            blocks=rng.integers(span,size=(span+3)//4)
            sampled=[(s+j)%span for s in blocks for j in range(4)][:span]
            times=np.bincount(sampled,minlength=span)[offsets]
            sub=np.sum(daily*times[:,None,None,None],axis=0)
        with np.errstate(invalid="ignore"):
            rate=sub[...,:2]/(sub[...,:2]+sub[...,2:])
        estimates.append(100*(rate[1]-rate[0]))
    for j,method in enumerate(METHODS):
        delta=np.array(estimates)[:,j,:]
        lo,hi=np.nanquantile(delta[1:],[.025,.975],axis=0)
        row=comp.loc[method]
        np.testing.assert_allclose(row.iloc[:-1].astype(float),
                                   [*delta[0],*lo,*hi,*np.isfinite(delta[1:]).sum(0)],atol=1e-8)
        tp,fp,fn,tn=counts[1,j]
        assert row.passed==bool(fp/(fp+tn)<=.10 and tp>=counts[0,j,0] and hi[1]<0)
    print("Verified every prior-date history, 99 daily thresholds, six confusion matrices, three decisions and all 399 paired resamples.")
if __name__=="__main__":
    main()
