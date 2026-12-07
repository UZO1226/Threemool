"""Check the conditional and unconditional attribution findings from archived paths."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from attribute import root

def main(replica, dest):
    cond, sensors=[],[]
    for world in ('v11','past148'):
        name=world+'.npz'
        with np.load(root/'e1286'/name) as z, np.load(replica/name) as copy:
            assert set(z)==set(copy)
            for key in z: np.testing.assert_array_equal(z[key],copy[key])
            v,obs,phi=(z[key] for key in ('outputs','observed','phi'))
        with np.load(root/'e1285'/name) as z:
            shift=z['paths'][-1,:,:,:-1]-z['observed'][:,None,:-1]
        d=v[7]-obs[:,None]
        terms=np.concatenate([(v[0]-obs[:,None])[None],phi])
        all_steps=np.ones_like(d,bool)
        all_steps[...,0]=False
        low,high=d < -1e-6,d > 1e-6
        def first(mask):
            return np.diff(mask.astype(int),axis=-1,prepend=0)==1
        for group,mask in [('all_after_first',all_steps),('lower',low),('higher',high),('fall_start',first(low)),('rise_start',first(high))]:
            means=terms[:,mask].mean(1)
            cond.append(dict(world=world,group=group,n=mask.sum(),direct=means[0],nh4=means[1],no3=means[2],do=means[3],
                  do_first=(v[4]-v[0])[mask].mean(),do_last=(v[7]-v[3])[mask].mean(),zero=np.sum(mask&(v[7]==0))))
        x=shift[...,2:].reshape(-1,3)
        y=phi[2,...,1:].ravel()
        beta=np.linalg.lstsq(x-x.mean(0),y-y.mean(),rcond=None)[0]
        for j in range(3):
            sensors.append(dict(world=world,sensor=j+1,increase=100*(x[:,j]>1e-9).mean(),decrease=100*(x[:,j]<-1e-9).mean(),mean=x[:,j].mean(),slope=beta[j]))
        nh=shift[...,0].ravel()
        print(world,'NH4 slope',np.cov(nh,phi[0,...,1:].ravel(),ddof=0)[0,1]/nh.var())
    for name in ('daily.csv','contrasts.csv'):
        assert (root/'e1286'/name).read_bytes()==(replica/name).read_bytes()
    for name,rows in [('conditions',cond),('sensors',sensors)]:
        df=pd.DataFrame(rows)
        df.to_csv(dest/('review_'+name+'.csv'),index=False)
        print(df.round(5).to_string(index=False))

if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
