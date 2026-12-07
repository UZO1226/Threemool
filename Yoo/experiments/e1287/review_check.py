"""Audit development overlap, the complete DO profile and NH4 sign agreement."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from replay import root

def check(replica, dest):
    raw=root/'e1287'
    for file in ['inputs.npz','legacy.npz','mapped.npz']:
        with np.load(raw/file) as a,np.load(replica/file) as b:
            assert set(a)==set(b)
            for key in a: np.testing.assert_array_equal(a[key],b[key])
    for file in ['daily.csv','effects.csv']:
        assert (raw/file).read_bytes()==(replica/file).read_bytes()
    with np.load(raw/'inputs.npz') as inputs:
        days=inputs['days']
    train=json.loads((root/'e30/prepared/data_manifest.json').read_text())['splits']['train']
    assert len(train)==188 and set(days)<=set(train)
    print('45 of 45 development dates in original 188 training dates')
    rows=[]
    nh={}
    for arm in ('legacy','mapped'):
        with np.load(raw/(arm+'.npz')) as z:
            obs=z['observed'][:,None]
            sim=z['direct'][0]
            full=z['full']
            print(arm,'factual DO2 MAE',abs(z['factual'][...,3]-obs[...,3]).mean())
        nh[arm]=full[...,0]-obs[...,0]
        for j in (2,3,4,5):
            delta=(sim[...,j]-obs[...,j]) if j<5 else sim[...,2:].max(-1)-obs[...,2:].max(-1)
            rows.append(dict(model=arm,channel=['DO1','DO2','DO3','max'][j-2],
                up=100*(delta>1e-6).mean(),down=100*(delta< -1e-6).mean(),
                up_001=100*(delta>.01).mean(),down_001=100*(delta<-.01).mean(),mae=abs(delta).mean()))
    a,b=nh.values()
    sign=lambda v: (v>1e-6).astype(int)-(v<-1e-6).astype(int)
    print('NH4 between-model MAE, same/opposite signs %, within-model MAEs',abs(a-b).mean(),100*(sign(a)==sign(b)).mean(),100*(sign(a)*sign(b)<0).mean(),abs(a).mean(),abs(b).mean())
    tab=pd.DataFrame(rows)
    tab.to_csv(dest/'review_channels.csv',index=False)
    print(tab.round(5).to_string(index=False))

if __name__=='__main__': check(Path(sys.argv[1]),Path(sys.argv[2]))
