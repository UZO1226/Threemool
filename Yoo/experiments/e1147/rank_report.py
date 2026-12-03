import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from predict_shares import base,OUT,HERE
sys.path.insert(0,str(HERE.parent/'e1145'))
from review_rank import bootstrap,targets,interval


def report():
    out=Path(os.getenv('E1147_TABLES',HERE))
    out.mkdir(parents=True,exist_ok=True)
    with np.load(OUT/'predictions.npz') as z:
        days=z['day']
        level=z['state'][:,:,:,0].mean(1).T
        mse={method:((pred-z['observed'])**2).sum(-1).mean((1,2)) for method,pred in
             [('last',z['last'][:,:,None,:]),('linear',z['linear']),('forest',z['forest'])]}
    starts=np.random.default_rng(1121).integers(81,size=(399,21,1))
    draws=np.vstack([np.arange(81),((starts+np.arange(4))%81).reshape(399,-1)[:,:81]])
    err=[]
    for mode,v in mse.items():
        reduction=100*(1-v[draws].mean(1)/mse['last'][draws].mean(1))
        err.append([mode,v.mean(),*interval(reduction),v[-27:].mean(),100*(1-v[-27:].mean()/mse['last'][-27:].mean())])
    pd.DataFrame(err,columns=['method','mse','pct_reduction','lo','hi','forward_mse','forward_pct']).to_csv(out/'forecast_error.csv',index=False)
    panels=[]
    for seed in base.OLD:
        with np.load(OUT/f'fit_{seed}.npz') as z,np.load(base.ROOT/f'e1146/fit_{seed}.npz') as ref:
            np.testing.assert_array_equal(days,z['day'])
            np.testing.assert_array_equal(days,ref['day'])
            assert z['digest'].item()==ref['digest'].item()
            panels.append(np.stack([ref['scores'][:,0],ref['scores'][:,2],z['scores']]).reshape(3,6,81,4).mean(-1))
    scores=np.concatenate([np.mean(panels,axis=0),level[None]])
    rho,_=bootstrap(scores,targets(),days)
    rows=[[n,*interval(x)] for n,x in zip(('last','window','forest','N'),rho)]
    for i,name in [(0,'last'),(1,'window'),(3,'N')]:
        rows.append(['forest minus '+name,*interval(rho[2]-rho[i])])
    pd.DataFrame(rows,columns=['condition','point','lo','hi']).to_csv(out/'rank.csv',index=False)
    v={'allocation_error_gate':bool(err[-1][2]>30),'closed_loop_candidate':bool(rho[2,0]>=.39 and interval(rho[2]-rho[0])[1]>0)}
    (out/'verdict.json').write_text(json.dumps(v,indent=2)+'\n')
    print(v,flush=True)
if __name__=='__main__':
    report()
