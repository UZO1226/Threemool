"""Independent metric reconstruction, cutoff mapping and budget interpolation checks."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/jio/fcsrl_src/results")
OUT=Path(os.getenv("E1166_OUT",ROOT/"e1166"))
TABLES=Path(os.getenv("E1166_TABLES",HERE))


def check(row,samples):
    valid=samples[1:][np.isfinite(samples[1:])]
    interval=np.percentile(valid,[2.5,97.5]) if len(valid) else [np.nan,np.nan]
    np.testing.assert_allclose(row,[samples[0],*interval,len(valid)],atol=1e-9,equal_nan=True)


def main():
    daily=[]
    with np.load(ROOT/"e1165/cal.npz") as z,np.load(ROOT/"e1116/calibration.npz") as old:
        nh=z["score"][2]
        levels=old["nh4"]
    for fit in range(113101,113109):
        with (np.load(OUT/f"fit_{fit}.npz") as z, np.load(ROOT/f"e1164/fit_{fit}.npz") as lib,
              np.load(ROOT/f"e1165/fit_{fit}.npz") as candidate, np.load(ROOT/f"e1156/run_4_{fit}.npz") as rec):
            days=z["day"]; qs=z["q"]
            np.testing.assert_array_equal(qs,[2.5,5,7.5,10,12.5,15,20,25,35])
            for archive in (lib,candidate,rec):
                np.testing.assert_array_equal(days,archive["day"])
                assert z["digest"]==archive["digest"]
            ids=np.arange(135)
            state=rec["state"]
            ncode=np.zeros((len(qs),len(ids)),int)
            for j in range(6):
                current=state[j,ncode,ids]
                rank=(np.searchsorted(levels[j],current,"left")+np.searchsorted(levels[j],current,"right"))/(2*len(levels[j]))
                ncode+=(rank<=np.percentile(nh[j],qs)[:,None])*(2**j)
            np.testing.assert_array_equal(ncode,z["code"][0,2])
            adaptive_code=candidate["flags"][:,[2,4,6]] @ (2**np.arange(6))
            by_world=[]
            for w,world_lib in enumerate(lib["library"]):
                fixed=world_lib[z["code"][w],ids]
                np.testing.assert_array_equal(fixed,z["metrics"][w])
                absolute=np.concatenate([world_lib[0][None],fixed.reshape(-1,135,4),world_lib[adaptive_code[w],ids]])
                by_world.append(absolute.reshape(-1,27,5,4).mean(2))
            daily.append(by_world)
    daily=np.mean(daily,axis=0)
    dates=days.astype("datetime64[D]")
    offsets=(dates-dates[0]).astype(int)
    span=offsets[-1]+1
    rng=np.random.default_rng(1121)
    blocks=[np.ones(27)]
    for _ in range(399):
        idx=[(s+j)%span for s in rng.integers(span,size=(span+3)//4) for j in range(4)]
        blocks.append(np.bincount(idx[:span],minlength=span)[offsets])
    v=np.array([np.average(daily,axis=2,weights=w) for w in blocks])
    d=v-v[:,:,:1]
    d[...,0]=-100*d[...,0]/v[:,:,:1,0]
    fixed=d[:,:,1:28].reshape(400,2,3,9,4)
    adaptive=d[:,:,28:]
    curves=pd.read_csv(TABLES/"curves.csv").set_index(["world","arm","q","metric"])
    contrasts=pd.read_csv(TABLES/"contrasts.csv").set_index(["world","adaptive","fixed","grid","metric"])
    support=pd.read_csv(TABLES/"support.csv").set_index(["world","adaptive","fixed","grid"])
    assert len(curves)==216 and len(contrasts)==120 and len(support)==30
    names=["F","H","N"]; metrics=["air_saving_pct","mean_nh4","nh4_minutes","do_minutes"]
    gates={}
    for w,world in enumerate(("recorded","clock")):
        for a,arm in enumerate(names):
            for i,q in enumerate(qs):
                for k,m in enumerate(metrics):check(curves.loc[world,arm,q,m],fixed[:,w,a,i,k])
        for var,base in [(0,0),(1,1),(2,2),(0,1),(0,2)]:
            for name,indices in [("full",list(range(9))),("coarse",[0,1,3,5,6,7,8]),("line",[6])]:
                test=adaptive[:,w,var]
                matched=np.full_like(test,np.nan)
                zeros=missing=0
                qbounds=(np.nan,np.nan)
                for b,target in enumerate(test[:,0]):
                    low=np.zeros(4); low_q=0.
                    for i in indices:
                        high=fixed[b,w,base,i]
                        if target>0 and low[0]<target<=high[0]:
                            p=(high[0]-target)/(high[0]-low[0])
                            mix=p*low+(1-p)*high
                            np.testing.assert_allclose(mix[0],target,atol=1e-10)
                            matched[b]=test[b]-mix
                            matched[b,0]=target
                            if b==0:qbounds=(low_q,qs[i])
                            elif low_q==0:zeros+=1
                            break
                        low,low_q=high,qs[i]
                    else:
                        missing+=int(b>0)
                prefix=(world,names[var],names[base],name)
                for k,m in enumerate(["matched_air",*metrics[1:]]):
                    check(contrasts.loc[prefix+(m,)],matched[:,k])
                np.testing.assert_allclose(support.loc[prefix],[*qbounds,zeros,missing],equal_nan=True)
                if name=="full" and var==base==0:
                    gates[world]=None if not np.isfinite(matched[:,1]).all() else bool(np.percentile(matched[1:,1],97.5)<0)
    assert json.loads((TABLES/"verdict.json").read_text())==dict(F_advantage=gates,both=None if None in gates.values() else all(gates.values()))
    print("Verified all codes against archived metrics, recorded N decisions independently, 216 curve rows, 120 contrasts, 30 support rows and joint verdict.")


if __name__=="__main__":
    main()
