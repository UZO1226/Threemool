"""Check each schedule using combinations of window indices and an independent bootstrap."""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/jio/fcsrl_src/results")
OUT=Path(os.getenv("E1164_OUT",ROOT/"e1164"))
TABLES=Path(os.getenv("E1164_TABLES",HERE))


def main():
    per_fit=[]
    sizes=[]
    for fit in range(113101,113109):
        with np.load(OUT/f"fit_{fit}.npz") as z, np.load(ROOT/f"e1137/fit_{fit}.npz") as ref:
            days=z["day"]
            np.testing.assert_array_equal(days,ref["day"])
            lib=z["library"]
            panel=z["panel"]
            flags=ref["actions"][[0,2]]
            ids=list(zip(ref["arm"],ref["setting"]))
            arms=[ids.index((a,20)) for a in ("F","H","N")]
            checks=np.empty_like(panel)
            checks[:,0]=lib[:,0]
            for j in range(135):
                slots=[np.flatnonzero(flags[w,arms[0],j,1:]) for w in range(2)]
                count=min(map(len,slots))
                assert z["target"][j]==count
                sizes.append(count)
                for s,windows in enumerate(slots):
                    masks=[sum(2**int(t) for t in cs) for cs in itertools.combinations(windows,count)]
                    checks[:,7+s,j]=lib[:,masks,j].mean(axis=1)
                for w in range(2):
                    for a,idx in enumerate(arms):
                        selected=np.flatnonzero(flags[w,idx,j,1:])
                        for capped,windows in enumerate((selected,selected[:2])):
                            code=sum(2**int(t) for t in windows)
                            checks[w,1+2*a+capped,j]=lib[w,code,j]
            np.testing.assert_allclose(panel,checks,atol=1e-10,rtol=1e-13)
            per_fit.append(checks.reshape(2,9,27,5,4).mean(3))
    daily=np.mean(per_fit,axis=0)
    offsets=(days.astype("datetime64[D]")-np.datetime64(days[0])).astype(int)
    span=offsets[-1]+1
    rng=np.random.default_rng(1121)
    weights=[np.ones(27)]
    for _ in range(399):
        ids=[(start+j)%span for start in rng.integers(span,size=(span+3)//4) for j in range(4)]
        weights.append(np.bincount(ids[:span],minlength=span)[offsets])
    v=np.array([np.average(daily,axis=2,weights=w) for w in weights])
    diff=v-v[:,:,:1]
    diff[...,0]=-100*diff[...,0]/v[:,:,:1,0]
    frame=pd.read_csv(TABLES/"results.csv").set_index(["world","arm","metric"])
    assert len(frame)==80 and frame.index.is_unique
    gates={}
    for w,world in enumerate(("recorded","clock")):
        for a,name in enumerate(("F","F_cap","H","H_cap","N","N_cap","matched_recorded","matched_clock",
                                  "matched_clock_minus_recorded","F_cap_minus_H_cap"),1):
            data=diff[:,w,a] if a<=8 else (diff[:,w,8]-diff[:,w,7] if a==9 else diff[:,w,2]-diff[:,w,4])
            for k,key in enumerate(("air_saving_pct","mean_nh4","nh4_minutes","do_minutes")):
                x=data[:,k]
                expected=[x[0],*np.percentile(x[1:],[2.5,97.5]),399,np.percentile(x[1:],95)]
                np.testing.assert_allclose(frame.loc[(world,name,key)].to_numpy(),expected,atol=1e-10)
        f=diff[:,w,2]
        upper=np.percentile(f[1:,1:],95,axis=0)
        gates[world]=bool(f[0,0]>=1 and np.percentile(f[1:,0],2.5)>0 and np.all(upper<=[.05,1860/432,720/432]))
    lo,hi=np.percentile(diff[1:,1,8,1]-diff[1:,1,7,1],[2.5,97.5])
    expected=dict(matched_clock_nh4="higher" if lo>0 else "lower" if hi<0 else "unresolved",
                  cap_by_world=gates, cap_both=all(gates.values()), matched_mean_cuts=np.mean(sizes))
    assert expected==json.loads((TABLES/"verdict.json").read_text())
    print("Rebuilt all matched subsets and capped prefixes, 80 interval rows and both verdicts.")
    print("Matched count distribution (episode-fit pairs, n=1080):",np.bincount(sizes,minlength=7))


if __name__=="__main__":
    main()
