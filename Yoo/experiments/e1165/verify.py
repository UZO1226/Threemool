"""Independently reconstruct decisions, daily metrics, paired mixing and intervals."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/jio/fcsrl_src/results")
OUT=Path(os.getenv("E1165_OUT",ROOT/"e1165"))
TABLES=Path(os.getenv("E1165_TABLES",HERE))


def check(row,x):
    boot=x[1:][np.isfinite(x[1:])]
    expected=[x[0],*np.percentile(boot,[2.5,97.5]),len(boot)] if len(boot) else [x[0],np.nan,np.nan,0]
    if "upper95" in row.index:
        expected.append(np.percentile(boot,95))
    np.testing.assert_allclose(row,expected,atol=1e-9,equal_nan=True)


def main():
    with np.load(OUT/"cal.npz") as cal,np.load(ROOT/"e1112/train.npz") as train:
        air=cal["air"]; scores=cal["score"]
        np.testing.assert_array_equal(air,np.sort(train["state"][:,1:,10].ravel()))
        training=cal["day"]
    panels=[]; freq=[]
    for fit in range(113101,113109):
        with np.load(OUT/f"fit_{fit}.npz") as z, np.load(ROOT/f"e1137/fit_{fit}.npz") as old:
            trace=z["trace"]
            flags=z["flags"]; prev=z["prev_air_norm"]; obs_score=z["score"]
            days=z["day"]
            assert len(days)==27 and max(training)<min(days)
            np.testing.assert_array_equal(days,old["day"])
            arms=z["arm"]; worlds=z["world"]
            policies=list(zip(old["arm"],old["setting"]))
            ids=[policies.index(x) for x in [("B",0),("F",20),("H",20),("N",20)]]
            np.testing.assert_array_equal(trace[:,[0,1,3,5]],old["trace"][[0,2]][:,ids])
            np.testing.assert_array_equal(prev,(trace[:,:,:,11:83:12,0]/9000).astype(np.float32))
            for a in range(3):
                for j in range(6):
                    i=2*a+2
                    th=np.quantile(scores[a,j],.2)
                    np.testing.assert_array_equal(flags[:,i-1,:,j],obs_score[:,i-1,:,j]<=th)
                    ranks=(np.searchsorted(air,prev[:,i,:,j],"left")+np.searchsorted(air,prev[:,i,:,j],"right"))/(2*len(air))
                    ix=ranks*.4*(scores.shape[-1]-1)
                    # Linear interpolation in the sorted calibration scores.
                    thresholds=np.interp(ix,np.arange(scores.shape[-1]),scores[a,j])
                    np.testing.assert_array_equal(flags[:,i,:,j],obs_score[:,i,:,j]<=thresholds)
            flow,nh,do=trace.reshape(2,7,27,5,95,3).transpose(5,0,1,2,3,4)
            panels.append(np.stack([flow.sum(-1)/4,nh.mean(-1),(nh>4).sum(-1)*15,(do>2).sum(-1)*15],axis=-1).mean(3))
            freq.append(flags.mean(2))
    off=(days.astype("datetime64[D]")-np.datetime64(days[0])).astype(int)
    span=off[-1]+1
    rng=np.random.default_rng(1121)
    weights=[np.ones(len(off))]
    for _ in range(399):
        idx=[(i+j)%span for i in rng.integers(span,size=(span+3)//4) for j in range(4)]
        weights.append(np.bincount(idx[:span],minlength=span)[off])
    means=np.array([np.average(np.mean(panels,axis=0),axis=2,weights=w) for w in weights])
    op=pd.read_csv(TABLES/"operating.csv").set_index(["world","arm","metric"])
    matched=pd.read_csv(TABLES/"matched.csv").set_index(["world","F_air_minus","metric"])
    rates=pd.read_csv(TABLES/"rates.csv").set_index(["world","arm"])
    assert len(op)==48 and len(matched)==24 and len(rates)==12
    keys=("air_saving_pct","mean_nh4","nh4_minutes","do_minutes")
    gate={}; better={}
    for w,world in enumerate(worlds):
        base=means[:,w,0]
        savings=100*(base[:,0:1]-means[:,w,:,0])/base[:,0:1]
        for a,arm in enumerate(arms[1:],1):
            np.testing.assert_allclose(rates.loc[world,arm],np.mean(freq,axis=0)[w,a],atol=1e-12)
            for k,key in enumerate(keys):
                check(op.loc[world,arm,key],savings[:,a] if k==0 else means[:,w,a,k]-base[:,k])
        x=means[:,w,2,1:]-base[:,1:]
        gate[world]=bool(savings[0,2]>=1 and np.percentile(savings[1:,2],2.5)>0 and
                         (np.percentile(x[1:],95,axis=0)<=[.05,1860/432,720/432]).all())
        for a in [1,4,6]:
            ok=(savings[:,a]>0)&(savings[:,2]>0)
            common=np.where(ok,np.minimum(savings[:,a],savings[:,2]),np.nan)
            def mix(i):
                p=np.divide(common,savings[:,i],out=np.full_like(common,np.nan),where=ok)
                return p[:,None]*means[:,w,i]+(1-p[:,None])*base
            diff=mix(2)-mix(a)
            np.testing.assert_allclose(diff[ok,0],0,atol=1e-9)
            for k,key in enumerate(("matched_air",*keys[1:])):
                check(matched.loc[world,arms[a],key],common if k==0 else diff[:,k])
            if a==1:
                better[world]=bool(np.percentile(diff[1:,1],97.5)<0) if ok.all() else None
    assert json.loads((TABLES/"verdict.json").read_text())==dict(operating=gate,passes_both=all(gate.values()),
        matched_advantage=better,matched_both=None if None in better.values() else all(better.values()))
    print("Original trajectories, prior-step air, decision thresholds, 48 operating rows, 24 day-mixture rows, 12 rate rows and verdicts matched.")


if __name__=="__main__":
    main()
