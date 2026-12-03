"""기증 조건, 재교정, 일정별 선택과 모든 구간을 별도로 검산한다."""
import json
import sys
import numpy as np
import pandas as pd
from conditional import HERE,ROOT,OUT,TABLES,FITS,SEEDS,BITS,QS,ARMS,MODES
sys.path.insert(0,str(HERE.parent/'e1153'))
from verify_excluded import best

def audit(n_bins=5):
    boundaries = np.arange(1, n_bins) / n_bins
    with np.load(OUT/'calibration.npz') as z:
        tags,donor,src,cut,train,nh=(z[k] for k in ('tags','donor','source','cut','train','nh'))
    assert len(train)==len(set(train))==81
    np.testing.assert_array_equal(tags,np.searchsorted(boundaries,nh,side='right'))
    with np.load(ROOT/'e1156/cal_3.npz') as ref:
        np.testing.assert_array_equal(train,ref['train'])
        np.testing.assert_array_equal(nh,ref['nh'].reshape(6,324))
    for a,arm in enumerate(ARMS):
        with np.load(ROOT/f'e1157/cal_{arm}_3.npz') as original:
            np.testing.assert_array_equal(src[a],original['source'].reshape(6,324))
    counts=np.stack([np.bincount(t,minlength=n_bins) for t in tags])
    assert np.all(counts.sum(axis=1) == 324) and counts.min() > 4
    if n_bins == 5:
        assert counts.min() >= 64 and counts.max() <= 65
    else:
        from scipy.stats import rankdata
        with np.load(ROOT/'e1112/train.npz') as raw:
            np.testing.assert_array_equal(raw['day'], train)
            levels = raw['state'][:,1:,0].reshape(324,6).T
        independent = (rankdata(levels, axis=1, method='average') - 0.5) / 324
        np.testing.assert_array_equal(independent, nh)
        independently_binned = np.searchsorted(boundaries, independent, side='right')
        np.testing.assert_array_equal(independently_binned, tags)
    for i,seed in enumerate(SEEDS):
        uniform=np.random.default_rng([seed,1158,0]).uniform(size=(6,324))
        for m in range(2):
            for j in range(6):
                for k,chosen in enumerate(donor[m,i,j]):
                    assert 0<=chosen<324 and chosen//4!=k//4
                    pool=np.array([n for n in range(324) if n//4!=k//4 and (not m or tags[j,n]==tags[j,k])])
                    assert pool[int(uniform[j,k]*len(pool))]==chosen
                vals=(nh[j]+src[:,j,donor[m,i,j]])/2
                np.testing.assert_allclose(cut[:,m,i,:,j],np.percentile(vals,QS,axis=1).T,atol=1e-15)
    report=pd.read_csv(TABLES/'contrasts.csv').set_index(['period','contrast'])
    donors=pd.read_csv(TABLES/'seeds.csv').set_index(['period','arm','mode','seed'])
    supp=pd.read_csv(TABLES/'support.csv').set_index(['period','arm','mode'])
    prior=pd.read_csv(HERE.parent/'e1157/contrasts.csv').set_index(['period','contrast'])
    assert len(report)==24 and len(donors)==160 and len(supp)==8
    checks={k:[] for k in ('F-CF','H-CH','F-H','interaction')}
    for g in (3,4):
        with np.load(OUT/f'donors_{g}.npz') as z:
            days,maps=z['day'],z['maps']
        assert len(days)==27 and not set(days)&set(train)
        for i,seed in enumerate(SEEDS):
            u=np.random.default_rng([seed,1158,g]).uniform(size=(6,135))
            for j in range(6):
                for b in range(n_bins):
                    np.testing.assert_array_equal(maps[0,i,j,b],np.floor(u[j]*324))
                    pool=np.flatnonzero(tags[j]==b)
                    np.testing.assert_array_equal(maps[1,i,j,b],pool[(u[j]*len(pool)).astype(int)])
        data=[];out=[]
        with np.load(ROOT/f'e1156/cal_{g}.npz') as ref:levels=ref['level']
        for fit in FITS:
            with np.load(OUT/f'run_{g}_{fit}.npz') as z,np.load(ROOT/f'e1156/run_{g}_{fit}.npz') as lib,np.load(ROOT/f'e1157/run_{g}_{fit}.npz') as prev:
                np.testing.assert_array_equal(z['day'],days)
                codes=z['codes'];state=lib['state'];ids=np.arange(135)
                outside=np.zeros_like(z['outside'])
                for j,bit in enumerate(BITS):
                    v=state[j,:bit,:,None]
                    ranks=((v>levels[j]).sum(-1)+(v>=levels[j]).sum(-1))/(2*len(levels[j]))
                    values=ranks[codes%bit,ids]
                    b=np.searchsorted(boundaries,values,side='right')
                    for a in range(2):
                        for m in range(2):
                            selected=maps[m,np.arange(20)[:,None,None],j,b[a,m],ids]
                            if m:np.testing.assert_array_equal(tags[j,selected],b[a,m])
                            mix=(values[a,m]+src[a,j,selected])/2
                            np.testing.assert_array_equal((codes[a,m]&bit)!=0,mix<=cut[a,m,:,:,j,None])
                    x=state[j,codes%bit,ids]
                    outside+=((x<levels[j].min())|(x>levels[j].max())).sum(-1)
                np.testing.assert_array_equal(outside,z['outside']);out.append(outside)
                actions=np.concatenate((np.zeros((1,135),int),lib['n'],prev['real'].reshape(-1,135),codes.reshape(-1,135)))
                panel=lib['library'][actions,ids].reshape(-1,27,5,4).mean(2)
                np.testing.assert_array_equal(panel,z['panel']);data.append(panel)
        p=np.mean(data,0);offset=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
        n=offset[-1]+1;rng=np.random.default_rng(1121); means=[p.mean(1)]
        for _ in range(399):
            ix=[(s+t)%n for s in rng.integers(n,size=(n+3)//4) for t in range(4)][:n]
            means.append(np.average(p,axis=1,weights=np.bincount(ix,minlength=n)[offset]))
        raw=np.stack(means);d=raw-raw[:,:1];d[:,:,0]*=-100/raw[:,:1,0]
        caps=np.array([best(d[:,i:i+5]) for i in range(1,d.shape[1],5)])
        vs={'F-H':caps[1]-caps[2]}
        for a,arm in enumerate(ARMS):
            real=caps[a+1]
            vs[arm+'-N']=real-caps[0]
            med=[]
            for m,mode in enumerate(MODES):
                start=3+40*a+20*m
                placebo=caps[start:start+20]
                med.append(np.median(placebo,axis=0))
                for i,seed in enumerate(SEEDS):
                    np.testing.assert_allclose(donors.loc[(g+1,arm,mode,seed)].gain,placebo[i,0]-caps[0,0],atol=1e-10)
                np.testing.assert_allclose(supp.loc[(g+1,arm,mode)].outside_fraction,np.mean(np.array(out)[:,a,m])/(6*135))
            u,c=med
            vs.update({arm+'-U'+arm:real-u,arm+'-C'+arm:real-c,'C'+arm+'-U'+arm:c-u,'C'+arm+'-N':c-caps[0]})
        vs['interaction']=vs['F-CF']-vs['H-CH']
        for k,v in vs.items():
            np.testing.assert_allclose(report.loc[(g+1,k)].values,[v[0],*np.quantile(v[1:],[.025,.975]),399],atol=1e-10)
            if k in checks:checks[k].append(bool(np.quantile(v[1:],.025)>0))
        for k in ('F-N','H-N','F-H'):
            np.testing.assert_allclose(report.loc[g+1,k],prior.loc[g+1,k],atol=1e-10)
    expected=dict(positive_lower_bounds=checks,F_periods_supported=sum(checks['F-CF']),
                  representation_supported=all(checks['F-H']+checks['interaction']))
    assert json.loads((TABLES/'verdict.json').read_text())==expected
    print(f'donor draws, {n_bins} bins, all 16 replay sets, 24 paired intervals, 160 seed rows, 8 support rows and verdict independently verified')
if __name__=='__main__':
    audit()
