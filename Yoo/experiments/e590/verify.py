"""Reconstruct early-program masks scalar by scalar and verify saved feasible schedules."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590 import early


def scalar_case(root,seed,stage,world):
    day,member,old,paths,neutral=early.evening.extend.load(root,seed,stage,world)
    with np.load(root/"e496_cross_policy_costs"/f"s{seed}"/f"{stage}_{world}_close.npz") as f:
        parent=f["mask"]
    with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
        actions,code=f["actions"],f["code"]
    rules=np.tile(parent,(24,1))
    for r in np.flatnonzero(code):
        for i,rule in enumerate(early.RULES):
            prefix=0
            for j,mode in enumerate(rule):
                lo,hi,_,_,base=actions[(1<<j)-1+prefix,r]
                wanted=(int(parent[r])>>j)&1
                if lo!=hi:
                    if j and mode:
                        wanted=int(base==lo)
                    elif j:
                        wanted=int(base==hi)
                    elif mode:
                        wanted=mode-1
                prefix=early.authority.dose.allowed_action(wanted,(),int(parent[r]),prefix,j)
                step=14+6*((code[r]-1)//3)+j
                assert paths[prefix,r,step,0]==(hi if prefix&(1<<j) else lo)
            rules[i,r]=prefix
    return (day,member,np.vstack((old,rules)),paths,neutral),code,parent


def run(root):
    b=pd.read_csv(HERE/"bounds.csv").set_index(["seed","stage","horizon","scope"])
    logs=pd.read_csv(HERE/"choices.csv")
    phys=pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","horizon","scope","world","end"])
    for (seed,stage),frame in logs.groupby(["seed","stage"]):
        cases=[scalar_case(root,seed,stage,w)[0] for w in early.authority.dose.pi.WORLDS]
        day,member=cases[0][:2]
        for (horizon,scope),g in frame.groupby(["horizon","scope"]):
            idx=(seed,stage,horizon,scope)
            labels=g.set_index(["day","member"]).loc[list(zip(day,member)),"program"].to_numpy()
            assert set(labels)<=set(early.SETS[scope])
            records=early.evening.audit(cases,labels,horizon,{})
            assert all(v["water"] for v in records)
            np.testing.assert_allclose(min(v["saving"] for v in records),b.loc[idx,"saving"],atol=1e-8,rtol=0)
            for v in records:
                cols=["air","nh","do","mean_nh","saving"]
                np.testing.assert_allclose([v[k] for k in cols],phys.loc[(*idx,v["world"],v["end"]),cols].to_numpy(float),atol=1e-8,rtol=0)
    assert len(b)==100
    print("Verified all published feasible assignments across 100 bound cells")


if __name__=="__main__":
    run(Path(sys.argv[1]))
