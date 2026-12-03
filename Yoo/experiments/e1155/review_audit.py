"""같은 날짜를 두 지표에 적용하고 실제 절감 축에서 단일 창 합을 대조한다."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from compare import HERE,ROOT,FITS,PERIODS,series,capacity,stats
import matched

rng=np.random.default_rng(1155)
result=[]
rates=[]
decomp=[]
def add(period, days, rank, metrics, choices, single):
    # metrics: 여섯 설정(N)과 다섯 설정(L), 날짜, 네 지표
    offset=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
    length=offset[-1]+1
    draws=[np.arange(len(days))]
    for _ in range(399):
        starts=rng.integers(length,size=(length+3)//4)
        counts=np.bincount(((starts[:,None]+np.arange(4))%length).ravel()[:length],minlength=length)
        draws.append(np.repeat(np.arange(len(days)),counts[offset]))
    rs=[]
    for d in draws:
        ranks=rankdata(rank[:,:,d],axis=-1)
        ranks-=ranks.mean(-1,keepdims=True)
        ranks/=np.linalg.norm(ranks,axis=-1,keepdims=True)
        rho=(ranks[:-1]*ranks[-1]).sum(-1).mean(1)
        rs.append(rho[2]-rho[0])
    means=np.stack([metrics[:,d].mean(1) for d in draws])
    v=means-means[:,:1]
    v[:,:,0]*=-100/means[:,:1,0]
    c=capacity(v[:,6:])-capacity(v[:,1:6])
    result.append((np.array(rs),c))
    for arm,chosen in enumerate(choices):
        # fit, setting, day, member, window
        sums=chosen.sum(-1)
        for i,q in enumerate([20,25,35,50,60]):
            rates.append([period,'NL'[arm],q,chosen[:,i].mean(),(sums[:,i]==0).mean(),
                          (chosen[:,i,...,:-1]*chosen[:,i,...,1:]).sum(-1).mean()])
    if single is not None:
        curves=[]
        for j,chosen in enumerate(choices):
            predicted=(chosen*single[:,None]).sum(-1).mean((0,3))
            idx=1+5*j
            a=v[:,idx:idx+5,:2].copy()
            pred=np.stack([predicted[:,d].mean(1) for d in draws])
            curves.append(np.concatenate([a,pred[:,:,None],np.zeros_like(pred[:,:,None])],axis=-1))
        for b in [1.,1.5,2.]:
            d=stats.crossing(curves[0],b)-stats.crossing(curves[1],b)
            for label,z in [('actual',d[:,1]),('sum',d[:,2]),('residual',d[:,1]-d[:,2])]:
                decomp.append([period,b,label,*stats.summary(z)])

bits=1<<np.arange(6)
for k in range(3):
    days,rank=series(k,'e1152')
    idx=np.arange(k*27,(k+1)*27)
    met=[]; commands=[[],[]];single=[]
    for f in FITS:
        with np.load(ROOT/f'e1144/controls_{f}.npz') as n,np.load(ROOT/f'e1152/eval_{f}_{k}.npz') as l,np.load(ROOT/f'e1143/fit_{f}.npz') as lib:
            met.append(np.concatenate([n['curves'][k][:,idx].mean(2),l['metrics'].reshape(5,27,5,4).mean(2)]))
            for c,store in zip([n['codes'][k,1:].reshape(5,81,5)[:,idx],l['codes'].reshape(5,27,5)],commands):
                store.append((c[...,None]&bits)!=0)
            x=lib['metrics'][:,:,1].reshape(64,81,5)
            single.append((x[bits][:,idx]-x[0,idx]).transpose(1,2,0))
    add(k+1,days,rank,np.mean(met,axis=0),np.array(commands),np.array(single))
for k,p in enumerate(PERIODS,4):
    days,panel=matched.load_period(p)
    parts=[];single=[];commands=[[],[]]
    for f in FITS:
        with np.load(ROOT/f'e1155/{p}_{f}.npz') as raw,np.load(ROOT/f'e1139/{p}_{f}.npz') as n,np.load(ROOT/f'e1151/{p}_{f}.npz') as l:
            parts.append(np.concatenate([raw['score'],raw['target'][None]]).mean(-1))
            single.append(raw['target'].transpose(1,2,0))
            ids=np.flatnonzero(n['arm']=='N')
            np.testing.assert_array_equal(n['setting'][ids],l['q'])
            commands[0].append(n['actions'][ids].reshape(5,27,5,6))
            commands[1].append(l['actions'].reshape(5,27,5,6))
    add(k,days,np.mean(parts,axis=0),np.concatenate([panel[:6],panel[-5:]]),np.array(commands),np.array(single))
r,c=np.array(result).transpose(1,0,2)
count=sum((r[a]-r[b])*(c[a]-c[b])>0 for a,b in itertools.combinations(range(5),2))
assert count[0]==4
pd.DataFrame({'agree':np.arange(11),'draws':np.bincount(count[1:],minlength=11)}).to_csv(HERE/'review_pairs.csv',index=False)
pd.DataFrame(rates,columns=['period','arm','q','fraction','zero_episode','adjacent_pairs']).to_csv(HERE/'review_rates.csv',index=False)
pd.DataFrame(decomp,columns=['period','budget','component','point','lo','hi','valid']).to_csv(HERE/'review_additive.csv',index=False)
