"""Paired success against daily logged-air replay and observed ceilings."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1199"))
from water_budget import ROOT, dates, inference, lp
OUT=Path(os.getenv("E1200_OUT", ROOT/"e1200"))
TABLES=Path(os.getenv("E1200_TABLES", HERE))


def main():
    replay=pd.read_csv(HERE.parent/"e139/replay.csv").set_index(["prefix","day"],verify_integrity=True)
    rows,arrays,verdict=[],{},{}
    for p in (108,148):
        calendar,keep=dates(p)
        days=calendar[keep]
        ref=replay.loc[[(p,d) for d in days]]
        assert ref.clipped_steps.eq(0).all()
        with np.load(ROOT/f"e1181/prefix{p}.npz") as z:
            panel=z["daily"][:,[0,2]][:,:,:,keep].transpose(0,3,1,2,4)[...,[0,1,3]]
        budget=.99*ref.air_m3.to_numpy()
        arrays[f"p{p}_days"]=days
        for basis in ("replay","observed"):
            caps=ref[[basis+"_nh4_min",basis+"_do_min"]].to_numpy()
            native=panel[:,:,:,2]
            air_ok=native[...,0]<=budget[None,:,None]+1e-7
            water_ok=(native[...,1:]<=caps[None,:,None,:]+1e-7).all(-1)
            fixed=air_ok & water_ok
            oracle=np.zeros_like(fixed)
            for s,d,a in np.ndindex(fixed.shape):
                pts=panel[s,d,a]
                w=lp.minimum_air(pts,caps[d])
                oracle[s,d,a]=w is not None and w@pts[:,0]<=budget[d]+1e-7
            assert (fixed<=oracle).all()
            for method,passed in (("native",fixed),("oracle",oracle)):
                b,r=np.moveaxis(passed.astype(int),2,0)
                counts=np.stack([b,r,r-b],-1)
                draws=100*inference(counts,days,np.ones(len(days),bool))
                lo,hi=np.percentile(draws[1:,2],[2.5,97.5])
                rows.append([p,basis,method,b.size,b.sum(),r.sum(),((r==1)&(b==0)).sum(),
                             ((r==0)&(b==1)).sum(),draws[0,2],lo,hi])
                key=f"p{p}_{basis}_{method}"
                arrays[key]=passed
                arrays[key+"_draws"]=draws
                if basis=="replay" and method=="native":
                    verdict[str(p)]=bool(lo>0)
            arrays[f"p{p}_{basis}_checks"]=np.stack([air_ok,water_ok],-1)
            arrays[f"p{p}_{basis}_targets"]=np.column_stack([budget,caps])
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"joint.npz",**arrays)
    table=pd.DataFrame(rows,columns=["prefix","basis","method","total","base","risk","risk_only","base_only","delta_pp","lo","hi"])
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(table.round(3).to_string(index=False))
    print(verdict)


if __name__=="__main__":
    main()
