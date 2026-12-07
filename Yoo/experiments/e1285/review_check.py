"""Audit the review against paths, the independent rerun, and fitted model settings."""
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from branch_length import base, root

def main(replica, output):
    rows=[]
    for world in ('v11','past148'):
        with np.load(root/'e1285'/f'{world}.npz') as z, np.load(replica/f'{world}.npz') as zz:
            assert set(z)==set(zz)
            for k in z: np.testing.assert_array_equal(z[k],zz[k])
            path,obs,days,hs=(z[k] for k in ('paths','observed','days','lengths'))
        with open(base.experiment.WORLDS[world],'rb') as f:
            fits=pickle.load(f)['models']
        constraints=np.array([[est.monotonic_cst for est in member] for member in fits])
        assert np.all(constraints==constraints[:1])
        assert (constraints[:,:,:5]==0).all() and (constraints[:,0,-10:]==-1).all()
        print(world,'fitted constraints nonzero', [np.flatnonzero(c).tolist() for c in constraints[0]])
        for key,arr,ref in [('nh',path[...,0],obs[...,0]),('do',path[...,2:].max(-1),obs[...,2:].max(-1))]:
            delta=arr-ref[None,:,None,:]
            for i,h in enumerate(hs):
                x=delta[i]
                rows.append(dict(world=world,chemical=key,h=h,up_pct=100*(x>1e-9).mean(),
                     down_pct=100*(x< -1e-9).mean(),flat_pct=100*(abs(x)<=1e-9).mean(),
                     signed_mean=x.mean(),abs_mean=abs(x).mean(),
                     last_abs=abs(x[...,np.arange(95)%h==h-1]).mean(),linear=h*abs(delta[0]).mean()))
            print(world,key,'days with increased distance',int((abs(delta[-1]).mean((1,2))>abs(delta[0]).mean((1,2))).sum()))
        day,=np.flatnonzero(days=='2021-09-27')
        print('September 27 member 0 transition 79 obs,12,95:',obs[day,79,0],path[2,day,0,79,0],path[3,day,0,79,0])
    for name in ('levels.csv','daily.csv','contrasts.csv'):
        assert (root/'e1285'/name).read_bytes()==(replica/name).read_bytes()
    df=pd.DataFrame(rows)
    df.to_csv(output,index=False)
    print(df.round(4).to_string(index=False))

if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
