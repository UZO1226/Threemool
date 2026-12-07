"""Verify allocation exposure, direction and influential dates on saved paths."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from allocation import root

def main(replica,dest):
    pairs=[]
    days_out=[]
    for model in ('legacy','mapped'):
        name=model+'.npz'
        with np.load(root/'e1288'/name) as z,np.load(replica/name) as rz:
            assert set(z)==set(rz)
            for k in z: np.testing.assert_array_equal(z[k],rz[k])
            x,f,days=z['states'],z['flows'],z['days']
        for j in (1,2):
            diff=f[j]-f[0]
            amt=diff.max(-1)
            np.testing.assert_allclose(amt,-diff.min(-1),atol=1e-10)
            src=diff.argmin(-1)+1
            dst=diff.argmax(-1)+1
            for a in (3,4,5):
                for b in (3,4,5):
                    if a!=b: pairs.append(dict(model=model,arm=['U','H','R'][j],source=a,destination=b,
                        pct=100*((src==a)&(dst==b)&(amt>1e-9)).mean()))
            print(model,j,'mean flow moved and percent of applied total',amt.mean(),100*amt.sum()/f[0].sum())
        print(model,'first transition identical, all states and DO',
              (x[1,:,:,0]==x[0,:,:,0]).all(-1).sum(),(x[1,:,:,0,2:]==x[0,:,:,0,2:]).all(-1).sum())
        print('NH4 mean absolute contrast',abs(x[1,...,0]-x[0,...,0]).mean())
        q=x[0,...,2:]
        hi=q.max(-1)>2
        print('maximum sensor share on violations',np.bincount(q.argmax(-1)[hi],minlength=3)*100/hi.sum())
        for key,flag in [('nh',x[...,0]>4),('do',(x[...,2:]>2).any(-1))]:
            diff=3*(flag[1].sum((1,2))-flag[0].sum((1,2)))
            print(model,key,'zero date count, sum',sum(diff==0),diff.sum(),'lowest and highest three',[(days[i],diff[i]) for i in np.r_[diff.argsort()[:3],diff.argsort()[-3:]]])
            days_out.extend(dict(model=model,metric=key,day=day,delta=value) for day,value in zip(days,diff))
    for name in ('daily.csv','effects.csv','gates.csv'):
        assert (root/'e1288'/name).read_bytes()==(replica/name).read_bytes()
    pd.DataFrame(pairs).to_csv(dest/'review_pairs.csv',index=False)
    pd.DataFrame(days_out).to_csv(dest/'review_days.csv',index=False)
    print(pd.DataFrame(pairs).round(2).to_string(index=False))
if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
