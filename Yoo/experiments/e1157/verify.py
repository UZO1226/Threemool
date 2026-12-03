"""저장된 기증일, 접두 상태와 일정 지표에서 주 결과 및 결정을 독립 검산한다."""
import json
import sys
import numpy as np
import pandas as pd
from feasibility import HERE, ROOT, OUT, TABLES, FITS, QS, BITS, SEEDS
sys.path.insert(0,str(HERE.parent/'e1153'))
from verify_excluded import best

def check():
    contrasts=pd.read_csv(TABLES/'contrasts.csv').set_index(['period','contrast'])
    donors=pd.read_csv(TABLES/'donors.csv').set_index(['period','seed'])
    common=pd.read_csv(HERE.parent/'e1156/review_fh.csv').set_index(['period','contrast'])
    assert len(contrasts)==16 and len(donors)==40
    passed={key:[] for key in ('F-PF','H-PH','F-H','interaction')}
    for group in (3,4):
        banks=[]
        with np.load(ROOT/f'e1156/cal_{group}.npz') as ref:
            days,levels=ref['day'],ref['level']
            for arm in ('F','H'):
                with np.load(OUT/f'cal_{arm}_{group}.npz') as z:
                    np.testing.assert_array_equal(ref['train'],z['train'])
                    np.testing.assert_array_equal(days,z['day'])
                    assert not set(days)&set(z['train'])
                    source=z['source']
                    for i in range(20):
                        noise=source[:,ref['donor'][i,:,None],ref['member'][i]]
                        np.testing.assert_array_equal(z['signal'][i],noise.reshape(6,135))
                        mixed=(source[:,ref['perm'][i]]+ref['nh'])/2
                        np.testing.assert_allclose(np.percentile(mixed,QS,axis=(1,2)),z['cut'][i],atol=1e-15)
                    banks.append((z['signal'],z['cut']))
        panels=[]
        for fit in FITS:
            with np.load(ROOT/f'e1156/run_{group}_{fit}.npz') as original,np.load(OUT/f'run_{group}_{fit}.npz') as z:
                assert z['digest']==original['digest']
                np.testing.assert_array_equal(days,z['day'])
                lib,states=original['library'],original['state']
                ids=np.arange(135)
                orig=np.concatenate((np.zeros((1,135),int),original['n']))
                parts=[lib[orig,ids].reshape(6,27,5,4).mean(2)]
                for arm,(noise,cuts) in enumerate(banks):
                    codes=z['codes'][arm]
                    for j,bit in enumerate(BITS):
                        v=states[j,:bit,:,None]
                        ref=levels[j]
                        ranks=((v>ref).sum(-1)+(v>=ref).sum(-1))/(2*len(ref))
                        act=(ranks[codes%bit,ids]+noise[:,None,j,:])/2<=cuts[:,:,j,None]
                        np.testing.assert_array_equal(act,(codes&bit)!=0)
                    all_codes=np.concatenate([z['real'][arm],codes.reshape(-1,135)])
                    parts.append(lib[all_codes,ids].reshape(-1,27,5,4).mean(2))
                panel=np.concatenate(parts)
                np.testing.assert_array_equal(panel,z['panel'])
                panels.append(panel)
        series=np.mean(panels,axis=0)
        off=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
        length=off[-1]+1
        rng=np.random.default_rng(1121)
        means=[series.mean(1)]
        for _ in range(399):
            ix=[(s+t)%length for s in rng.integers(length,size=(length+3)//4) for t in range(4)][:length]
            means.append(np.average(series,axis=1,weights=np.bincount(ix,minlength=length)[off]))
        raw=np.stack(means)
        d=raw-raw[:,:1]
        d[:,:,0]*=-100/raw[:,:1,0]
        c=np.stack([best(d[:,i:i+5]) for i in range(1,d.shape[1],5)])
        retained=[]
        for name,idx in [('F',1),('H',22)]:
            placebo=c[idx+1:idx+21]
            median=np.median(placebo,axis=0)
            retained.append(c[idx]-median)
            for i,seed in enumerate(SEEDS):
                np.testing.assert_allclose(donors.loc[(group+1,seed),'P'+name+'_minus_N'],placebo[i,0]-c[0,0],atol=1e-10)
            for code,values in [(name+'-N',c[idx]-c[0]),('P'+name+'-N',median-c[0]),(name+'-P'+name,c[idx]-median)]:
                np.testing.assert_allclose(contrasts.loc[(group+1,code)].values,[values[0],*np.percentile(values[1:],[2.5,97.5]),399],atol=1e-10)
        for code,values in [('F-H',c[1]-c[22]),('interaction',retained[0]-retained[1])]:
            np.testing.assert_allclose(contrasts.loc[(group+1,code)].values,[values[0],*np.percentile(values[1:],[2.5,97.5]),399],atol=1e-10)
        for code in ('F-N','H-N','F-H'):
            np.testing.assert_allclose(contrasts.loc[(group+1,code)],common.loc[(group+1,code)],atol=1e-10)
        for code in passed:
            passed[code].append(bool(contrasts.loc[(group+1,code),'lo']>0))
    expected=dict(positive_lower_bounds=passed,F_periods_supported=sum(passed['F-PF']),
                  representation_supported=all(passed['interaction']+passed['F-H']))
    assert json.loads((TABLES/'verdict.json').read_text())==expected
    print('4 source-matched calibration banks, 16 evaluation sets, all donor actions, 16 paired contrasts, 40 donor rows and decision verified')
if __name__=='__main__':
    check()
