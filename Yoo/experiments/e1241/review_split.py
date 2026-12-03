"""Rebuild trajectory score contributions and compare independent date halves."""
import numpy as np
import pandas as pd
import torch
from update import HERE, OUT, old, project


def cos(x,y):
    denom=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.divide((x*y).sum(-1),denom,out=np.zeros_like(denom),where=denom>0)


def moments(agent,z):
    obs=z['obs']
    with torch.no_grad():
        h=[]
        for batch in np.array_split(obs.reshape(-1,13),32):
            x=agent._t(agent.obs_normalizer(batch))
            h.append(agent.pi[:-1](agent.policy_input(x)).numpy())
    hidden=np.concatenate(h)
    x=np.column_stack((hidden,np.ones(len(hidden)))).reshape(*obs.shape[:-1],-1)
    v=z['values']
    c=np.stack([v[...,0]/4,15*(v[...,1]>4),15*(v[...,2]>2)],axis=-1)
    rt=c[:,:,::-1].cumsum(2)[:,:,::-1]
    r=len(obs)
    centered=(rt-rt.mean(0))*r/(r-1)
    score=z['eps']/z['sigma']
    grad=np.einsum('retm,ret,retf->emf',centered,score,x,optimize=True)/r
    return grad,x


def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    rows=[]
    for seed in range(8):
        with np.load(OUT/f'fit_{seed}.npz') as z:
            by_path,phi=moments(old.load('full',seed),z)
            full=by_path.mean(0)
            np.testing.assert_allclose(full,z['grads'],atol=.01,rtol=.0001)
            pred=z['steps']@full.T
        for split,mask in [('alternate',np.arange(80)//5%2==0),('time',np.arange(80)<40)]:
            a,b=[by_path[m].mean(0) for m in (mask,~mask)]
            pa,pb=[project(-g[0]/np.linalg.norm(g[0]),g[1:]) for g in (a,b)]
            step=-.02*a[0]/np.sqrt(np.mean((phi[:,mask]@a[0])**2))
            rows.append([seed,split,*cos(a,b),cos(pa,pb),step@b[0],cos(full[0],full[1]),*pred[:,0],*pred[:,1]])
    table=pd.DataFrame(rows,columns=['seed','split','air','nh','do','projected_cos','other_air','air_nh','air_pred','proj_pred','nh_pred','proj_nh_pred'])
    table.to_csv(HERE/'review_split.csv',index=False)
    print(table.round(3).to_string(index=False))
    print(table.groupby('split').mean().round(3))


if __name__=='__main__':
    main()
