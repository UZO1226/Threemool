import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from compare_inputs import HERE,RAW,SOURCE,MODES,base

sys.path.insert(0,str(HERE.parent/'e1145'))
from review_rank import bootstrap,targets,interval


def report():
    out=Path(os.getenv('E1148_TABLES',HERE))
    out.mkdir(exist_ok=True,parents=True)
    with np.load(SOURCE/'predictions.npz') as z,np.load(RAW/'omit.npz') as h:
        days=z['day']
        nh=z['state'][:,:,:,0].mean(1).T
        observed=z['observed']
        mse={m:np.square(x-observed).sum(-1).mean((1,2)) for m,x in
             [('last',z['last'][:,:,None]),('measured',z['forest']),('omit',h['forecast'])]}
        mse['simulated']=np.square(z['paths']-observed[:,None]).sum(-1).mean((1,2,3))
    panels=[]
    for fit in base.OLD:
        with np.load(RAW/f'fit_{fit}.npz') as h,np.load(SOURCE/f'fit_{fit}.npz') as s,np.load(base.ROOT/f'e1146/fit_{fit}.npz') as a:
            for z in (h,s,a):
                np.testing.assert_array_equal(z['day'],days)
            assert h['digest']==s['digest']==a['digest']
            np.testing.assert_array_equal(h['modes'],MODES)
            panels.append(np.stack([a['scores'][:,0],a['scores'][:,2],s['scores'],h['scores'][:,0],h['scores'][:,1]]))
    inputs=np.mean(panels,axis=0).reshape(5,6,81,4).mean(-1)
    inputs=np.concatenate([inputs,nh[None]])
    names=['last','window','simulated','measured','omit','N']
    y=targets()
    rho,_=bootstrap(inputs,y,days)
    forward=np.array([np.mean([spearmanr(v[j,-27:],y[j,-27:]).statistic for j in range(6)]) for v in inputs])
    rows=[[name,*interval(r),f] for name,r,f in zip(names,rho,forward)]
    decisions={}
    for m in MODES:
        i=names.index(m)
        for other in ('last','simulated','N'):
            k=names.index(other)
            delta=rho[i]-rho[k]
            rows.append([m+' minus '+other,*interval(delta),forward[i]-forward[k]])
        decisions[m+'_rank_gate']=bool(rho[i,0]>=.39 and interval(rho[i]-rho[0])[1]>0)
    decisions['measured_above_simulated']=bool(interval(rho[3]-rho[2])[1]>0)
    decisions['closed_loop_candidate']=decisions['omit_rank_gate']
    pd.DataFrame(rows,columns=['condition','point','lo','hi','forward']).to_csv(out/'ranks.csv',index=False)
    starts=np.random.default_rng(1121).integers(81,size=(399,21,1))
    ix=np.vstack([np.arange(81),((starts+np.arange(4))%81).reshape(399,-1)[:,:81]])
    baseerr=mse['last']
    rows=[]
    for name,x in mse.items():
        gain=100*(1-x[ix].mean(1)/baseerr[ix].mean(1))
        rows.append([name,x.mean(),*interval(gain),100*(1-x[-27:].mean()/baseerr[-27:].mean())])
    pd.DataFrame(rows,columns=['condition','mse','reduction','lo','hi','forward']).to_csv(out/'errors.csv',index=False)
    (out/'verdict.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(decisions,flush=True)

if __name__=='__main__':
    report()
