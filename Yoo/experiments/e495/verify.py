"""Independently enforce each mask on the only shared fit decision of seeds 10 and 14."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp
import shared


def run(root):
    records=[]
    candidates={}
    for s in (10,14):
        for stage in shared.STAGES:
            cells=[shared.info.read(root,s,stage,w) for w in shared.WORLDS]
            keys=shared.row_keys(cells[0],"date_clock")
            active=set(keys)-{("inactive",0)}
            candidates[s,stage]=active
            if stage=="fit":
                candidates[s,"cells"]=cells
    common=candidates[10,"fit"]&candidates[14,"fit"]
    assert len(common)==1 and not (candidates[10,"check"] & candidates[14,"check"])
    clash=common.pop()
    masks=shared.info.MASKS
    for s in (10,14):
        cells=candidates[s,"cells"]
        keys=shared.row_keys(cells[0],"date_clock")
        labels=sorted(set(keys))
        ids=np.array([labels.index(k) for k in keys])
        cube=np.stack([np.concatenate([c[4][ids==j].sum(0) for c in cells],axis=1) for j in range(len(labels))])
        n=len(labels)*len(masks)
        req=LinearConstraint(np.repeat(np.eye(len(labels)),len(masks),axis=1),1,1)
        lim=np.tile(shared.info.LIMIT,4)
        cap=LinearConstraint(cube.reshape(n,-1).T,-np.inf,lim)
        for j,mask in enumerate(masks):
            lo=np.zeros((len(labels),len(masks)))
            lo[labels.index(clash),j]=1
            result=milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(lo.ravel(),1),constraints=[req,cap])
            assert result.success or result.status==2,result.message
            if result.success:
                chosen=result.x.reshape(len(labels),-1).argmax(1)
                assert chosen[labels.index(clash)]==j
                assert (cube[np.arange(len(labels)),chosen].sum(0)<=shared.info.LIMIT+1e-8).all()
            records.append(dict(seed=s,day=clash[0],step=clash[1],mask=mask,possible=result.success))
    out=pd.DataFrame(records)
    overlap=set.intersection(*(set(out.query("seed==@s and possible")["mask"]) for s in (10,14)))
    assert not overlap
    out.to_csv(shared.HERE/"conflict.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
