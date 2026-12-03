"""Evaluate both engines on their own trajectories with the original joint gate."""
from itertools import product
import numpy as np
import pandas as pd
from portability import HERE,OUT,allowed_days,anchors

def daily(paths):
    v=paths.reshape(5,33,5,95,3)
    return np.stack([.25*v[...,0].sum(3),15*(v[...,1]>4).sum(3),15*(v[...,2]>2).sum(3)],axis=-1).mean(2)

def evaluate():
    days=allowed_days()
    episodes=list(product(days,range(5)))
    rows=[]
    diagnostics=[]
    for world,group in product(['v11','past148'],['even','odd']):
        seeds=list(range(int(group=='odd'),8,2))
        original=anchors(world,group,seeds,episodes)
        with np.load(OUT/f'{world}_{group}.npz') as z:
            candidate=z['values']
            direct=z['max_diff'].max()
        diagnostics.append([world,group,direct,*np.max(abs(original-candidate),axis=(0,1,2))])
        for engine,paths in [('torch',original),('numpy',candidate)]:
            scores=daily(paths)
            for period,sl in [('early',slice(0,16)),('late',slice(16,33)),('all',slice(None))]:
                mean=scores[:,sl].mean(1)
                a,b=mean[0],mean[1:].mean(0)
                delta=a-b
                air_pct=100*delta[0]/b[0]
                joint=a[0]<=.99*b[0] and (delta[1:]<=0).all()
                rows.append([world,group,period,engine,*a,*b,air_pct,*delta[1:],joint])
    frame=pd.DataFrame(rows,columns='world group period engine ensemble_air ensemble_nh ensemble_do members_air members_nh members_do air_pct nh_delta do_delta joint'.split())
    frame.to_csv(HERE/'comparison.csv',index=False)
    diag=pd.DataFrame(diagnostics,columns='world group shared_air_max path_air_max path_nh_max path_do_max'.split())
    diag.to_csv(HERE/'diagnostics.csv',index=False)
    print(diag.round(6).to_string(index=False))
    print(frame[['world','group','period','engine','air_pct','nh_delta','do_delta','joint']].round(3).to_string(index=False))

if __name__=='__main__':
    evaluate()
