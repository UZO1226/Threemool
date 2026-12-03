"""Determine whether one clock and sensor table can meet the constraints across actors."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e495"))
import shared

info=shared.info
MODES=("clock","ammonia","direction","both","rotated")


def labels(case,mode):
    day,member,code,direction,_,paths,_=case
    active=np.flatnonzero(code)
    step=14+6*((code[active]-1)//3)
    change=paths[0,active,step-1,1].astype(np.float32)>paths[0,active,step-3,1].astype(np.float32)
    for offset in (1,2,3):
        points=paths[:,active,step-offset]
        np.testing.assert_array_equal(points,np.broadcast_to(points[:1],points.shape))
    sign=direction[active].copy()
    if mode=="rotated":
        for date in np.unique(day[active]):
            ix=np.flatnonzero(day[active]==date)
            ix=ix[np.argsort(member[active[ix]])]
            np.testing.assert_array_equal(member[active[ix]],np.arange(5))
            change[ix]=np.roll(change[ix],1)
            sign[ix]=np.roll(sign[ix],1)
    if mode in ("clock","direction"):
        change[:]=False
    if mode in ("clock","ammonia"):
        sign[:]=0
    keys=[(0,0,0)]*len(day)
    for row,t,up,side in zip(active,step,change,sign):
        keys[row]=(int(t),int(up),int(side))
    return keys


def screen(root,pilot):
    seeds=shared.SEEDS[:1] if pilot else shared.SEEDS
    cases={(s,p,w):info.read(root,s,p,w) for s in seeds for p in shared.STAGES for w in shared.WORLDS}
    for (s,p,w),c in cases.items():
        other=cases[s,p,"raw"]
        for a,b in zip(c[:3],other[:3]):
            np.testing.assert_array_equal(a,b)
        assert (c[4][c[2]==0]==0).all()
    tested=[]
    records=[]
    witness=[]
    solutions={}
    for mode in MODES:
        tags={k:labels(c,mode) for k,c in cases.items()}
        names=sorted(set().union(*(set(v) for v in tags.values())))
        lookup={k:i for i,k in enumerate(names)}
        ids={k:np.array([lookup[t] for t in v]) for k,v in tags.items()}
        by_seed={}
        for s in seeds:
            blocks=[]
            for p in shared.STAGES:
                for w in shared.WORLDS:
                    key=s,p,w
                    block=np.zeros((len(names),len(info.MASKS),2,4))
                    np.add.at(block,ids[key],cases[key][4])
                    blocks.append(block)
            by_seed[s]=np.concatenate(blocks,axis=2)
        passed=set()
        for size in range(1,len(seeds)+1):
            for subset in combinations(seeds,size):
                ctx=dict(mode=mode,size=size,seeds=",".join(map(str,subset)))
                if size>1 and any(x not in passed for x in combinations(subset,size-1)):
                    tested.append(dict(**ctx,passed=False,reason="subset"))
                    continue
                costs=np.concatenate([by_seed[s] for s in subset],axis=2)
                choice=info.feasible(costs,False)
                tested.append(dict(**ctx,passed=choice is not None,reason="solved"))
                if choice is None:
                    continue
                passed.add(subset)
                for i,tag in enumerate(names):
                    if tag[0]:
                        witness.append(dict(**ctx,step=tag[0],nh_rise=tag[1],pi_direction=tag[2],mask=info.MASKS[choice[i]]))
                for s in subset:
                    for p in shared.STAGES:
                        for w in shared.WORLDS:
                            key=s,p,w
                            case=cases[key]
                            pick=choice[ids[key]]
                            trace=case[5][pick,np.arange(len(pick))]
                            for j,end in enumerate((95,120)):
                                a,b=(info.assign.raw.measures(v[:,:end]).mean(0) for v in (trace,case[6]))
                                diff=a-b
                                score=np.r_[100*diff[0]/b[0],diff[1:]]
                                np.testing.assert_allclose(score,case[4][np.arange(len(pick)),pick,j].sum(0),atol=1e-8,rtol=0)
                                assert (score<=info.LIMIT+1e-8).all()
                                records.append(dict(**ctx,seed=s,stage=p,world=w,end=end,saving_pct=-score[0],
                                                    air_m3=diff[0],nh_min=diff[1],do_min=diff[2],mean_nh=diff[3]))
        print(mode,max(map(len,passed),default=0),flush=True)
        solutions[mode]=passed
    assert solutions["clock"]=={(s,) for s in seeds if s in (12,14)}
    for mode in ("ammonia","direction"):
        assert solutions["clock"]<=solutions[mode]<=solutions["both"]
    assert solutions["clock"]<=solutions["rotated"]
    if not pilot:
        for name,rows in (("bounds",tested),("witness",witness),("metrics",records)):
            pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    screen(a.root,a.pilot)
