"""위약의 정보 시한, 실제 선택, 달력 재표집 및 비교 판정을 검산한다."""
import json
import sys
import numpy as np
import pandas as pd
from placebo import FITS, SEEDS, BITS, QS, OUT, TABLES, HERE, ROOT
sys.path.insert(0,str(HERE.parent/'e1153'))
from verify_excluded import best

def audit():
    rows=pd.read_csv(TABLES/'summary.csv',dtype={'period':str}).set_index(['period','rule'])
    byseed=pd.read_csv(TABLES/'seeds.csv',dtype={'period':str}).set_index(['period','seed'])
    assert len(rows)==30 and len(byseed)==120 and rows.index.is_unique and byseed.index.is_unique
    folds=[]
    for group in range(5):
        with np.load(OUT/f'cal_{group}.npz') as z:
            days,train=z['day'],z['train']
            cuts,noise=z['cuts'],z['noise']
            assert not set(days)&set(train)
            for i,seed in enumerate(SEEDS):
                perm=z['perm'][i]
                np.testing.assert_array_equal(np.sort(perm),np.arange(len(train)))
                h=z['source']
                mix=(h[:,perm,:]+z['nh'])/2
                np.testing.assert_allclose(np.percentile(mix,QS,axis=(1,2)),cuts[i],atol=1e-15,rtol=0)
                for j in range(6):
                    np.testing.assert_array_equal(noise[i,j].reshape(27,5),
                        h[j,z['donor'][i,:,None],z['member'][i]])
            if group==4:
                with np.load(OUT/'cal_3.npz') as prior:
                    np.testing.assert_array_equal(prior['cuts'],cuts)
            reference=z['level']
        fits=[]
        for f in FITS:
            with np.load(OUT/f'run_{group}_{f}.npz') as z:
                np.testing.assert_array_equal(days,z['day'])
                states,lib=z['state'],z['library']
                c=z['codes']
                indices=np.arange(135)
                for j in range(6):
                    pre=np.arange(64)%int(BITS[j])
                    np.testing.assert_array_equal(states[j],states[j,pre])
                    # 각 접두의 중간 경험 백분위를 직접 계산한다.
                    a=states[j,:int(BITS[j]),:,None]
                    b=reference[j]
                    ranks=((a>b).sum(-1)+(a>=b).sum(-1))/(2*len(b))
                    actual=ranks[c%int(BITS[j]),indices]
                    expect=(actual+noise[:,None,j,:])/2<=cuts[:,:,j,None]
                    np.testing.assert_array_equal(expect,(c & BITS[j])!=0)
                arms=np.concatenate([np.zeros((1,135),int),z['n'],z['l'],c.reshape(-1,135)])
                panel=lib[arms,indices].reshape(-1,27,5,4).mean(2)
                np.testing.assert_array_equal(z['panel'],panel)
                fits.append(panel)
        folds.append((days,np.mean(fits,axis=0)))
    for label,(d,p) in [('early',(np.concatenate([x[0] for x in folds[:3]]),
                                   np.concatenate([x[1] for x in folds[:3]],axis=1))),
                         *[(str(k+1),v) for k,v in enumerate(folds)]]:
        off=(d.astype('datetime64[D]')-np.datetime64(d[0])).astype(int)
        rng=np.random.default_rng(1121);length=off[-1]+1
        samples=[p.mean(1)]
        for _ in range(399):
            count=np.zeros(length,int)
            path=[(j+t)%length for j in rng.integers(length,size=(length+3)//4) for t in range(4)][:length]
            np.add.at(count,path,1)
            samples.append(np.average(p,axis=1,weights=count[off]))
        raw=np.stack(samples)
        delta=raw-raw[:,:1]
        delta[:,:,0]*=-100/raw[:,:1,0]
        cap=np.array([best(delta[:,i:i+5]) for i in range(1,delta.shape[1],5)])
        g=cap[2:]-cap[0]
        median=np.median(g,axis=0)
        vals=[cap[0],cap[1],cap[1]-cap[0],median,cap[1]-cap[0]-median,*g]
        expected=[rows.loc[(label,k)] for k in ('N','L','L-N','median-N','L-median')]+[byseed.loc[(label,s)] for s in SEEDS]
        for value,rec in zip(vals,expected):
            np.testing.assert_allclose(rec.values,[value[0],*np.quantile(value[1:],[.025,.975])],atol=1e-10,rtol=0,err_msg=str(rec.name))
        if label=='early':
            actual=vals[2][0]
            assert abs(actual-0.3850118478013964)<1e-12
            outcome=json.loads((TABLES/'verdict.json').read_text())
            small,large=g[:,0].min(),g[:,0].max()
            decision='real_above_all' if actual>large else 'placebo_reproduces' if small<=actual<=large and actual>0 and median[0]>=actual/2 else 'unresolved'
            assert decision==outcome['decision'] and int((g[:,0]>actual).sum())==outcome['higher']
    print('5 calibration banks, 40 process replays, all seed actions and schedules, 150 summaries and primary decision verified')
if __name__=='__main__':
    audit()
