"""Verify delivered volume and time profiles, concentrations and paired estimates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from replay import HERE, NAMES, OUT, ROOT, TABLES, old


def main():
    train = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]["train"]
    days = [train[k] for k in range(148,188) if not 161 <= k < 168]
    diffs = pd.read_csv(TABLES/"contrasts.csv").set_index(["first","second","world","metric"],verify_integrity=True)
    wins = pd.read_csv(TABLES/"wins.csv").set_index(["first","second"],verify_integrity=True)
    daily = np.load(OUT/"daily.npz")["daily"]
    scales, max_error = [], 0.
    offsets = (np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
    length = offsets[-1]+1
    drng, srng = np.random.default_rng(1121), np.random.default_rng(198)
    samples = [(np.arange(8), np.arange(33))]
    for _ in range(399):
        starts = drng.integers(length,size=(length+3)//4)
        selected = [(k+t)%length for k in starts for t in range(4)][:length]
        ix = [i for k in selected for i in np.flatnonzero(offsets==k)]
        samples.append((srng.integers(8,size=8), ix))
    _, records = old.load_development(None)
    for w, world in enumerate(("v11","past148")):
        for s in range(8):
            with np.load(OUT/f"{world}_{s}.npz") as z:
                data = z["values"].reshape(5,33,5,95,3)
                np.testing.assert_equal(z["days"],days)
            for a, arm in enumerate(("full","frozen")):
                path = ROOT/f"e174/main/{arm}/seed_{s}/{world}_off.npz"
                with np.load(path) as ref:
                    for k,d in enumerate(days):
                        ix = np.flatnonzero(ref["day"]==d)
                        np.testing.assert_equal(ref["member"][ix],np.arange(5))
                        for j,field in enumerate(("air","nh4","do")):
                            np.testing.assert_allclose(data[a,k,:,:,j],ref[field][ix],atol=1e-8,rtol=0)
            air=data[...,0]
            volumes=air.sum(-1)*.25
            target=np.minimum(volumes[0],volumes[1])
            for a in range(2):
                factor=target/volumes[a]
                scales.extend(factor.ravel().tolist())
                np.testing.assert_allclose(air[2+a],air[a]*factor[:,:,None],atol=1e-8,rtol=0)
            max_error=max(max_error,float(np.max(np.abs(volumes[2:]-target))))
            np.testing.assert_allclose(air[4],np.broadcast_to((target/23.75)[:,:,None],air[4].shape),atol=1e-8,rtol=0)
            metrics=np.stack([volumes.mean(-1),3*(data[...,1]>4).sum((2,3)),3*(data[...,2]>2).sum((2,3))],axis=-1)
            np.testing.assert_allclose(daily[w,s],metrics,atol=1e-7,rtol=0)
            if s==0:
                # Independent sklearn dynamics on all five profiles, first day and member zero.
                env=old.fast.BatchEnv({days[0]:records[days[0]]},old.fast.Dynamics(old.WORLDS[world]/"surrogate.pkl"))
                env.reset([(days[0],0)]*5)
                for t in range(95):
                    env.step(air[:,0,0,t]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],data[:,0,0,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),data[:,0,0,t,2],atol=1e-8,rtol=0)
    assert max_error<1e-6
    for a,b in wins.index:
        delta=daily[:,:,NAMES.index(a)]-daily[:,:,NAMES.index(b)]
        v=delta[:,:,:,1:].mean(2)
        np.testing.assert_equal(wins.loc[(a,b)].to_numpy(),[(v<0).all((0,2)).sum(),(v>0).all((0,2)).sum()])
        draws=np.stack([delta[:,ss][:,:,dd].mean((1,2)) for ss,dd in samples])
        for w,world in enumerate(("v11","past148")):
            for j,metric in enumerate(("air_m3","nh4_min","do_min")):
                np.testing.assert_allclose(diffs.loc[(a,b,world,metric)].to_numpy(),
                    [draws[0,w,j],*np.quantile(draws[1:,w,j],[.025,.975])],rtol=0,atol=1e-7)
    print("Verified 32 source schedules, all 13200 episode replays and budgets, all estimates and 399 draws.")
    print("Maximum volume error m3",max_error,"minimum and median profile multiplier",np.min(scales),np.median(scales))


if __name__ == "__main__":
    main()
