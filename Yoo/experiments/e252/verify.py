"""Check support, selected timestamps, direction and paired responses against sensor TSV."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def verify(raw, output):
    assert sha256(raw.read_bytes()).hexdigest() == "0a8d06be567d012f5d3791763c9d910c83aac4787d5183a7a505c9b4fc7c9a82"
    sensor = pd.read_csv(raw,sep="\t",parse_dates=["DATETIME"]).set_index("DATETIME")
    qcols = [f"Q_air_{i}" for i in range(1,6)]
    do = [f"DO_{j}" for j in (1,2,3)]
    dt = pd.Timedelta(minutes=15)
    windows = pd.read_csv(output/"windows.csv",parse_dates=["timestamp"])
    pairs = pd.read_csv(output/"pairs.csv",parse_dates=["event","control"])
    responses = pd.read_csv(output/"responses.csv",parse_dates=["event"])
    for p,w in windows.groupby("prefix"):
        t = pd.DatetimeIndex(w.timestamp)
        old = sensor.loc[t-dt,qcols].to_numpy()
        new = sensor.loc[t,qcols].to_numpy()
        tot0,tot1 = old.sum(1),new.sum(1)
        def shares(x,v):
            return np.divide(x,v[:,None],where=v[:,None]>0,out=np.zeros_like(x))
        diff = shares(new,tot1)-shares(old,tot0)
        rec,don = np.argmax(diff,axis=1), np.argmin(diff,axis=1)
        near = (tot0>0)&(tot1>0)&(abs(tot1-tot0)<=100)&(abs(tot1-tot0)<=.05*tot0)
        rows = np.arange(len(w))
        delta = new-old
        move = (near & (diff.max(1)>=.02) & (diff.min(1)<=-.02)
                & (delta[rows,rec]>=50) & (delta[rows,don]<=-50))
        np.testing.assert_array_equal(w.eligible,move&(rec>=2)&(don>=2))
        np.testing.assert_array_equal(w.stable,near&(abs(diff).max(1)<=.005))
        np.testing.assert_array_equal(w.move,move)
        subset = pairs[pairs.prefix==p]
        used = sorted(list(subset.event)+list(subset.control))
        assert all(b-a>=4*dt for a,b in zip(used,used[1:]))
        for r in subset.itertuples():
            a,b=r.event,r.control
            assert a in set(w.loc[w.eligible,"timestamp"]) and b in set(w.loc[w.stable,"timestamp"])
            assert a.date()!=b.date()
            row = t.get_loc(a)
            assert (rec[row]+1,don[row]+1)==(r.recipient,r.donor)
            cols = [do[r.recipient-3],do[r.donor-3],"NH4"]
            for h in (1,4):
                sel = responses[(responses.scope=="paired")&(responses.prefix==p)&(responses.event==a)&(responses.minutes==15*h)].iloc[0]
                def at(k):
                    return (sensor.loc[a+k*dt,cols]-sensor.loc[b+k*dt,cols]).to_numpy(float)
                for x,kind in ((at(h)-at(0),"measured"),(h*(at(0)-at(-1)),"trend")):
                    np.testing.assert_allclose([x[0]-x[1],x[2]],[sel[kind+"_do"],sel[kind+"_nh4"]],atol=1e-10)
    m = pd.read_csv(output/"metrics.csv")
    for r in m.itertuples():
        f=responses[(responses.prefix==r.prefix)&(responses.scope==r.scope)&(responses.minutes==r.minutes)]
        if r.half != "all":
            f=f[f.half==r.half]
        err = abs(f[r.method+"_"+r.target]-f["measured_"+r.target])
        np.testing.assert_allclose(np.mean([err[f.day==d].mean() for d in set(f.day)]),r.mae,atol=1e-10)
    print(f"Verified {len(windows)} windows, {len(pairs)} pairs and {len(m)} day-weighted metrics.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    verify(args.raw,args.out)
