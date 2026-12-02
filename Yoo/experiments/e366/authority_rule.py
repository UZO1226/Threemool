"""Fit a recovery switch using currently executable shielded airflow candidates."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e365"))
import sensor_rule as s

FEATURES=(*s.FEATURES,"base_flow","requested_change","executable_change")


def load(root,seed,stage):
    data=s.load(root,seed,stage)
    extra=np.zeros((*data.active.shape,3))
    for w,world in enumerate(s.WORLDS):
        cell=Path(f"s{seed}")/stage/world
        with np.load(root/"e363_recovery_only"/cell/"recovery.npz") as f:
            rows=np.flatnonzero(data.active[w])
            t=6*((f["code"][rows]-1)//3)+12
            base,goal,candidate=f["audit"][rows,t].T
            wanted=np.clip(goal-base,-450,450)
            change=candidate-base
            permitted=(wanted*change>0)&(np.abs(change)<=np.abs(wanted))
            move=np.where(permitted,change,0.)
            np.testing.assert_array_equal(data.paths[w,1,rows,t,0],np.where(permitted,candidate,base))
            extra[w,rows]=np.column_stack((base,goal-base,move))
    data.x=np.concatenate((data.x,extra),axis=-1)
    return data


def hindsight(root):
    out=[]
    for seed in range(10,15):
        stages=[load(root,seed,stage) for stage in ("fit","check")]
        x=np.concatenate([d.x for d in stages],axis=1)
        enabled=np.concatenate([d.active for d in stages],axis=1)
        for count in (len(s.FEATURES),len(FEATURES)):
            best=-np.inf
            for rule in s.rules(x[:,:,:count],enabled):
                scores=[]
                for d in stages:
                    use=s.switches(rule,d.x,d.active)
                    delta=(d.delta*use[:,:,None,None]).mean(axis=1)
                    if (delta[:,:,1:]>[0,0,.05]).any():
                        break
                    scores.append((-100*delta[:,:,0]/d.base[:,:,:,0].mean(axis=1)).min())
                if len(scores)==2 and min(scores)>best+1e-12:
                    best=min(scores)
                    selected=rule
            j,cut,low=selected
            out.append(dict(seed=seed,features=count,feature=FEATURES[j] if j>=0 else "constant",
                            threshold=cut,low_on=low,worst_pct=best,half=best>=.5))
        assert out[-1]["worst_pct"]>=out[-2]["worst_pct"]-1e-10
    pd.DataFrame(out).to_csv(HERE/"hindsight.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    s.run(root,loader=load,features=FEATURES,output=HERE)
    old=pd.read_csv(s.HERE/"rules.csv")
    new=pd.read_csv(HERE/"rules.csv").merge(old,on=["seed","stage","fold"],validate="one_to_one")
    assert len(new)==65 and (new.train_worst_pct_x>=new.train_worst_pct_y-1e-10).all()
    hindsight(root)
