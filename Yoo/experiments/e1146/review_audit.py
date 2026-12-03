"""Recalculate the review's date-block comparisons and allocation errors."""
import sys
import numpy as np
import pandas as pd
from zonal import HERE, MODES, masked, base

sys.path.insert(0,str(HERE.parent/'e1145'))
from review_rank import bootstrap,targets,interval


def recorded_errors(fractions):
    errors=[]
    explained=fractions.mean(0).var(0)/fractions.var((0,1))
    for held in np.array_split(np.arange(81),3):
        train=np.setdiff1d(np.arange(81),held)
        mu=fractions[train].mean(0)
        dif=fractions-mu
        for t in range(12,73,12):
            h=slice(t,t+12)
            x=dif[train,t-1]
            slope=(x[:,None]*dif[train,h]).sum(0)/(x*x).sum(0)
            hist=dif[:,t-4:t].reshape(81,-1)
            gram=hist[train].T@hist[train]
            penalty=.001*gram.trace()/gram.shape[0]
            coef=np.linalg.solve(gram+np.eye(len(gram))*penalty,hist[train].T@dif[train,h].mean(1))
            models=[fractions[held,t-1,None],mu[h],mu[h]+dif[held,t-1,None]*slope,
                    mu[h]+(hist[held]@coef)[:,None]]
            errors.append([np.mean(np.square(y-fractions[held,h]).sum(-1)) for y in models])
    mse=np.mean(errors,axis=0)
    print('clock variance fraction',explained,'MSE relative to last',mse/mse[0])


def main():
    env,_,_=base.setup()
    with np.load(base.ROOT/'e1112/train.npz') as f:
        days=f['day']
        level=f['state'][:,1:,0].reshape(81,4,6).mean(1).T
    panels=[]
    for fit in base.OLD:
        with np.load(base.ROOT/f'e1146/fit_{fit}.npz') as f:
            np.testing.assert_array_equal(days,f['day'])
            panels.append(f['scores'].reshape(6,4,81,4).mean(-1))
    s=np.concatenate([np.mean(panels,axis=0).transpose(1,0,2),level[None]])
    y=targets()
    rows=[]
    for stage in range(7):
        ix=slice(stage-1,stage) if stage else slice(None)
        r,_=bootstrap(s[:,ix],y[ix],days)
        for name,values in [('N',r[4]),('last minus N',r[0]-r[4]),('mean minus N',r[1]-r[4]),
                            ('window minus N',r[2]-r[4]),('window minus last',r[2]-r[0]),
                            ('day minus window',r[3]-r[2]),('mean minus last',r[1]-r[0])]:
            rows.append([stage,name,*interval(values)])
    pd.DataFrame(rows,columns=['stage','condition','point','lo','hi']).to_csv(HERE/'review_stage.csv',index=False)
    recorded_errors(np.stack([env.day_data[d]['frac'] for d in days]))

if __name__=='__main__':
    main()
