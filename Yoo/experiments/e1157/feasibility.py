"""각 가능성 신호의 자체 교정일 위약을 만들어 원 일정에서 운전한다."""
import os
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1156'))
import placebo
from capacity import capacity, stats

ROOT=placebo.ROOT
REF=placebo.base.REF
FITS=placebo.FITS
QS=placebo.QS
BITS=placebo.BITS
SEEDS=placebo.SEEDS
ARMS={'F':'feasibility','H':'head'}
OUT=Path(os.getenv('E1157_OUT',ROOT/'e1157'))
TABLES=Path(os.getenv('E1157_TABLES',HERE))

def save(name,**kw):
    OUT.mkdir(parents=True,exist_ok=True)
    part=OUT/f'{name}.part.npz'
    np.savez_compressed(part,**kw)
    part.replace(OUT/f'{name}.npz')

def calibrate():
    import torch
    torch.set_num_threads(1)
    bank=REF.bank()
    with np.load(ROOT/'e1112/train.npz') as z:
        days=z['day']
        state=z['state'][:,1:]
    with np.load(ROOT/'e1116/calibration.npz') as reference,np.load(ROOT/'e1121/cutoffs.npz') as original:
        np.testing.assert_array_equal(days,reference['day'])
        for arm,which in ARMS.items():
            raw=REF.signals(bank[which],state).reshape(324,6,32).transpose(1,2,0)
            np.testing.assert_array_equal(np.sort(raw,axis=-1),reference[which])
            score=np.array([[REF.percentile(ref,v) for ref,v in zip(refs,sigs)]
                            for refs,sigs in zip(reference[which],raw)]).mean(1).reshape(6,81,4)
            for group in (3,4):
                with np.load(ROOT/f'e1156/cal_{group}.npz') as z:
                    perm,donor,member=z['perm'],z['donor'],z['member']
                    nh=z['nh']
                    np.testing.assert_array_equal(z['train'],days)
                    np.testing.assert_array_equal(z['level'],reference['nh4'])
                    assert not set(days)&set(z['day'])
                    test=z['day']
                unshuffled=np.quantile(((score+nh)/2).reshape(6,-1),QS/100,axis=1)
                np.testing.assert_allclose(unshuffled,original[which],rtol=0,atol=2e-15)
                cuts=[];noise=[]
                for order,day,m in zip(perm,donor,member):
                    cuts.append(np.quantile(((score[:,order,:]+nh)/2).reshape(6,-1),QS/100,axis=1))
                    noise.append(score[:,day[:,None],m].reshape(6,135))
                save(f'cal_{arm}_{group}',day=test,train=days,source=score,cut=cuts,signal=noise,actual_cut=unshuffled)

def run(group,fit):
    p=placebo.LATER[group-3]
    with np.load(ROOT/f'e1156/run_{group}_{fit}.npz') as lib,np.load(ROOT/f'e1139/{p}_{fit}.npz') as old:
        days=old['day']; ids=np.arange(135)
        np.testing.assert_array_equal(lib['day'],days)
        assert old['digest']==lib['digest']
        states,library=lib['state'],lib['library']
        codes=[];real=[]
        panel=[lib['panel'][:6]]
        for arm in ARMS:
            idx=[np.flatnonzero((old['arm']==arm)&(old['setting']==q)).item() for q in QS]
            chosen=old['actions'][idx]@BITS
            actual=library[chosen,ids]
            np.testing.assert_array_equal(actual,REF.metrics(old['trace'][idx]))
            real.append(chosen)
            with np.load(OUT/f'cal_{arm}_{group}.npz') as z,np.load(ROOT/f'e1156/cal_{group}.npz') as ref:
                np.testing.assert_array_equal(z['day'],days)
                cuts,signal=z['cut'],z['signal']
                action=np.zeros((len(SEEDS),len(QS),135),dtype=np.int64)
                for j in range(6):
                    level=REF.percentile(ref['level'][j],states[j])
                    mixed=(level[action,ids]+signal[:,None,j,:])/2
                    action+=(mixed<=cuts[:,:,j,None])*BITS[j]
            codes.append(action)
            panel.extend([actual.reshape(5,27,5,4).mean(2),
                          library[action,ids].reshape(-1,27,5,4).mean(2)])
        save(f'run_{group}_{fit}',day=days,real=real,codes=codes,panel=np.concatenate(panel),digest=lib['digest'])
    print('완료',group,fit,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='calibrate':
        calibrate()
    else:
        run(*map(int,sys.argv[1:]))
