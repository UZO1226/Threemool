from pathlib import Path
import numpy as np
root=Path('/home/jio/fcsrl_src/results/e1268')
for w in ('v11','past148'):
    with np.load(root/f'{w}.npz') as z:
        tr,init,days,idx,ev,levels=[z[k] for k in ('trace','initial','day','index','event','levels')]
    ref,air,nh=tr[0],tr[0,:,:,0],tr[0,:,:,1]
    pre=np.column_stack([init,nh[:,:-1]])
    ep,t=idx.T
    new=pre[ep,t]<=4
    inherited=init>4
    daymax=tr[6,:,:,1]>4
    print(w,'max/near counts',sum(air[ep,t]==9000),sum(air[ep,t]>=8000),len(ep),'new max',sum(air[ep[new],t[new]]==9000),sum(new))
    print('span, best excess',np.median(levels[:,0,0]-levels[:,36,0]),np.median(levels[:,:37,0].min(1)-4))
    print('initial dates',days[inherited[::5]],'initial uninterrupted',np.logical_and.accumulate(nh[inherited]>4,axis=1).sum(),'maxday inherited/total',daymax[inherited].sum(),daymax.sum())
    print('July15 ref/max',*[15*(a.reshape(-1,5,95)[days=='2021-07-15']).sum()/5 for a in [nh>4,daymax]])
    delta=((tr[4,:,:,1]>4).sum(1)-(nh>4).sum(1)).reshape(-1,5).mean(1)*15
    print('advance sum, June18, other, plus minus',delta.sum(),delta[days=='2021-06-18'],delta[days!='2021-06-18'].sum(),(delta>0).sum(),(delta<0).sum())
    ids=np.where(ev>=0)[0]
    prevtimes=ev[ids,None]+np.arange(-3,1)
    print('one hour pre',np.median(air[ids[:,None],prevtimes].mean(1)),np.median(pre[ids,ev[ids]-3]))
    print('hour-max air pct, NH and DO minutes',100*(tr[2,:,:,0].sum()/air.sum()-1),*[15*((tr[2,:,:,j]>lim).sum()-(ref[:,:,j]>lim).sum())/450 for j,lim in [(1,4),(2,2)]])
