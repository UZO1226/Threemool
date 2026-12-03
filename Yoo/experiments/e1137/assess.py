"""Report date-paired concentrations and measured operating points by world."""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import json
import os

import numpy as np
import pandas as pd

from worlds import HERE, OUT, REF, WORLDS, replay

spec = spec_from_file_location("matched_air",HERE.parent/"e1121/report.py")
stats = module_from_spec(spec)
spec.loader.exec_module(stats)
TABLES = Path(os.getenv("E1137_TABLES", HERE))


def assess():
    panels=[]
    for fit in replay.prev.SEEDS:
        with np.load(OUT/f"fit_{fit}.npz") as z:
            np.testing.assert_array_equal(z["world"],WORLDS)
            days,arms,q=z["day"],z["arm"],z["setting"]
            trace=z["trace"].reshape(-1,135,95,3)
            panels.append(REF.metrics(trace).reshape(3,len(arms),27,5,4).mean(axis=3))
    absolute=np.einsum("bd,wadk->wbak",stats.weights(days),np.mean(panels,axis=0))
    delta=absolute-absolute[:,:,:1]
    delta[:,:,:,0]*=-100/absolute[:,:,0:1,0]
    contrasts=[]; matched=[]; operating=[]; decisions={}
    metrics=("air_m3","nh","nh_minutes","do_minutes")
    qi=np.flatnonzero((arms=="N")&(q==25)).item()
    for wi,world in enumerate(WORLDS):
        neutral=absolute[wi,:,0]
        n25=delta[wi,:,qi]
        moves=n25-delta[0,:,qi]
        for label,values,names in (("neutral",neutral,metrics),("neutral_minus_recorded",neutral-absolute[0,:,0],metrics),
                                   ("N25",n25,stats.METRICS),("N25_minus_recorded",moves,stats.METRICS)):
            for j,metric in enumerate(names):
                operating.append([world,label,metric,*stats.summary(values[:,j])])
        n_supported=[]; f_supported=[]
        for budget in (1.,1.5):
            at={a:stats.crossing(delta[wi,:,arms==a,:].transpose(1,0,2),budget) for a in ("F","H","N","U")}
            for a,points in at.items():
                for j,k in enumerate(stats.METRICS):
                    matched.append([world,a,budget,k,*stats.summary(points[:,j])])
            ok={}
            for lhs,rhs in (("U","N"),("H","F"),("N","F")):
                s=stats.summary(at[lhs][:,1]-at[rhs][:,1])
                contrasts.append([world,budget,lhs+"-"+rhs,*s])
                ok[lhs]=bool(s[3]==399 and s[1]>0)
            n_supported.append(ok["U"])
            f_supported.append(ok["H"] and ok["N"] and bool(np.all(at["F"][0,1:]<=[.05,1860/432,720/432])))
        decisions[world]=dict(N_over_U=all(n_supported),F_over_H_N=all(f_supported),
                              operating_shift=bool(abs(moves[0,0])>.3 or abs(moves[0,1])>.015),
                              neutral_shift=bool(abs(neutral[0,1]-absolute[0,0,0,1])>.1))
    cols=["point","lo","hi","valid"]
    TABLES.mkdir(parents=True,exist_ok=True)
    for name,labels,rows in (("contrasts",["world","budget","contrast"],contrasts),
                             ("matched",["world","arm","budget","metric"],matched),
                             ("operating",["world","rule","metric"],operating)):
        pd.DataFrame(rows,columns=labels+cols).to_csv(TABLES/(name+".csv"),index=False)
    (TABLES/"verdict.json").write_text(json.dumps(decisions,indent=2)+"\n")
    print(decisions)


if __name__=="__main__":
    assess()
