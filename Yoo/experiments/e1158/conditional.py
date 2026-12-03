"""현재 NH4 구간과 시각을 맞춰 같은 모델의 신호를 재배정한다."""
from pathlib import Path
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1157'))
from feasibility import ROOT,FITS,SEEDS,REF,QS,BITS
OUT=Path(os.getenv('E1158_OUT',ROOT/'e1158'))
TABLES=Path(os.getenv('E1158_TABLES',HERE))
ARMS=('F','H')
MODES=('unconditional','conditional')

def save(name,**data):
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/f'{name}.part.npz'
    np.savez_compressed(p,**data)
    p.replace(OUT/f'{name}.npz')

def bins(x, n_bins=5):
    return np.minimum((n_bins*x).astype(int),n_bins-1)

def calibrate(n_bins=5):
    with np.load(ROOT/'e1156/cal_3.npz') as z:
        nh=z['nh'].reshape(6,324);train=z['train']
    sources=[]
    for arm in ARMS:
        with np.load(ROOT/f'e1157/cal_{arm}_3.npz') as z:
            np.testing.assert_array_equal(z['train'],train)
            sources.append(z['source'].reshape(6,324))
    sources=np.stack(sources)
    tags=bins(nh, n_bins)
    index=np.arange(324)
    cut=np.empty((2,2,20,5,6))
    donor=np.empty((2,20,6,324),np.int32)
    for i,seed in enumerate(SEEDS):
        u=np.random.default_rng([seed,1158,0]).random((6,324))
        for j in range(6):
            for k in index:
                other=index//4!=k//4
                for m,allowed in enumerate((other,other&(tags[j]==tags[j,k]))):
                    pool=index[allowed]
                    donor[m,i,j,k]=pool[int(u[j,k]*len(pool))]
            for m in range(2):
                mixed=(sources[:,j,donor[m,i,j]]+nh[j])/2
                cut[:,m,i,:,j]=np.percentile(mixed,QS,axis=1).T
    save('calibration',source=sources,train=train,nh=nh,tags=tags,donor=donor,cut=cut)
    for group in (3,4):
        with np.load(ROOT/f'e1156/cal_{group}.npz') as z:
            days=z['day'];assert not set(days)&set(train)
        maps=np.empty((2,20,6,n_bins,135),np.int32)
        for i,seed in enumerate(SEEDS):
            u=np.random.default_rng([seed,1158,group]).random((6,135))
            for j in range(6):
                for b in range(n_bins):
                    for m,pool in enumerate((index,index[tags[j]==b])):
                        maps[m,i,j,b]=pool[(u[j]*len(pool)).astype(int)]
        save(f'donors_{group}',day=days,maps=maps)

def run(group,fit,n_bins=5):
    with np.load(OUT/'calibration.npz') as z:
        cuts,src=z['cut'],z['source']
    with np.load(OUT/f'donors_{group}.npz') as z:
        days,maps=z['day'],z['maps']
    with np.load(ROOT/f'e1156/cal_{group}.npz') as ref,np.load(ROOT/f'e1156/run_{group}_{fit}.npz') as lib,np.load(ROOT/f'e1157/run_{group}_{fit}.npz') as orig:
        np.testing.assert_array_equal(days,lib['day'])
        np.testing.assert_array_equal(days,orig['day'])
        assert lib['digest']==orig['digest']
        actual,states,metrics=orig['real'],lib['state'],lib['library']
        neutral=np.concatenate([np.zeros((1,135),int),lib['n'],actual.reshape(10,135)])
        ids=np.arange(135)
        panel=[metrics[neutral,ids].reshape(16,27,5,4).mean(2)]
        codes=np.zeros((2,2,20,5,135),np.int64)
        outside=np.zeros(codes.shape[:-1],int)
        for j,bit in enumerate(BITS):
            values=states[j,codes,ids]
            levels=REF.percentile(ref['level'][j],values)
            tags=bins(levels, n_bins)
            outside+=((values<ref['level'][j,0])|(values>ref['level'][j,-1])).sum(-1)
            for a in range(2):
                for m in range(2):
                    donor=maps[m,np.arange(20)[:,None,None],j,tags[a,m],ids]
                    mixed=(levels[a,m]+src[a,j,donor])/2
                    codes[a,m]+=bit*(mixed<=cuts[a,m,:,:,j,None])
        panel.append(metrics[codes,ids].reshape(-1,27,5,4).mean(2))
        save(f'run_{group}_{fit}',day=days,codes=codes,panel=np.concatenate(panel),outside=outside)
    print('완료',group,fit,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='calibrate':
        calibrate()
    else:
        run(*map(int,sys.argv[1:]))
