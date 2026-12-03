"""원 경로의 물리량과 배분을 다시 만들고 달력 블록별 표와 판정을 대조한다."""
import json
import numpy as np
import pandas as pd

from locked_worlds import HERE, ROOT, OUT, TABLES, WORLDS, ARMS, METRICS, REF

LIMIT=np.array([.05,1860/432,720/432])


def check_bounds(row,x):
    expected=[x[0],*np.percentile(x[1:],[2.5,97.5]),399,np.percentile(x[1:],95)]
    np.testing.assert_allclose(row[['point','lo','hi','draws','upper95']].astype(float),expected,atol=2e-10)


def main():
    _,_,source,_=REF.T.base.world('raw')
    with np.load(REF.OUT/'calibration.npz') as z:
        training=z['day']
    profile=np.mean([source.day_data[d]['frac'] for d in training],axis=0)
    with np.load(OUT/'daily.npz') as z:
        days,raw,p=(z[k] for k in ('day','by_fit','p'))
        np.testing.assert_array_equal(z['world'],WORLDS)
        np.testing.assert_array_equal(z['arm'],('B',*ARMS))
    lock=json.loads((HERE.parent/'e1161/locked.json').read_text())
    np.testing.assert_array_equal(p,[lock[a]['partial'] for a in ARMS])
    assert len(training)==81 and len(days)==27 and max(training)<min(days)
    recorded=np.stack([source.day_data[d]['frac'] for d in days])
    for i,fit in enumerate(range(113101,113109)):
        with np.load(ROOT/f'e1137/fit_{fit}.npz') as z,np.load(ROOT/f'e1157/run_4_{fit}.npz') as old:
            assert z['digest']==old['digest']
            np.testing.assert_array_equal(z['day'],days)
            np.testing.assert_array_equal(z['world'],WORLDS)
            frac=z['frac']
            np.testing.assert_array_equal(frac[0],recorded)
            np.testing.assert_allclose(frac[1],np.broadcast_to(recorded.mean(1,keepdims=True),frac[1].shape))
            np.testing.assert_allclose(frac[2],np.broadcast_to(profile,frac[2].shape))
            np.testing.assert_allclose(frac.sum(-1),1)
            indices=[list(zip(z['arm'],z['setting'])).index(pair) for pair in [('B',0),('F',20),('H',20),('N',20)]]
            path=z['trace'][:,indices].reshape(3,4,27,5,95,3)
            totals=np.stack([path[...,0].sum(-1)/4,path[...,1].mean(-1),
                15*np.count_nonzero(path[...,1]>4,axis=-1),15*np.count_nonzero(path[...,2]>2,axis=-1)],axis=-1)
            np.testing.assert_allclose(totals.mean(axis=3),raw[i],atol=1e-10)
    op=pd.read_csv(TABLES/'operating.csv').set_index(['world','arm','metric'])
    neutral=pd.read_csv(TABLES/'neutral.csv').set_index(['world','metric'])
    pair=pd.read_csv(TABLES/'paired.csv').set_index(['world','contrast','metric'])
    prior=pd.read_csv(HERE.parent/'e1161/operating.csv').query("mode=='partial'").set_index(['arm','metric'])
    dates=days.astype('datetime64[D]')
    offsets=(dates-dates[0]).astype(int)
    span=offsets[-1]+1
    rng=np.random.default_rng(1121)
    weights=[np.ones(27)]
    for _ in range(399):
        seq=[(s+j)%span for s in rng.integers(span,size=(span+3)//4) for j in range(4)][:span]
        weights.append(np.bincount(seq,minlength=span)[offsets])
    base=raw.mean(0)[:,0]
    avg=np.array([np.average(base,axis=1,weights=w) for w in weights])
    curves={}
    common={}
    flags={}
    superior=[]
    for j,world in enumerate(WORLDS):
        for k,metric in enumerate(('air_m3',*METRICS[1:])):
            check_bounds(neutral.loc[world,metric],avg[:,j,k])
        flags[world]={}
        for a,arm in enumerate(ARMS):
            delta=raw[:,j,a+1].mean(axis=0)-base[j]
            for prob,target in [(p[a],curves),(min(p[:2]),common)]:
                path=base[j]+prob*delta
                v=np.array([np.average(path,axis=0,weights=w) for w in weights])-avg[:,j,:]
                v[:,0]*=-100/avg[:,j,0]
                target[world,arm]=v
            v=curves[world,arm]
            flags[world][arm]=dict(saves_within_caps=bool(np.all(v[0,1:]<=LIMIT+1e-12) and np.quantile(v[1:,0],.025)>0),
                upper_within=bool(np.all(np.quantile(v[1:,1:],.95,axis=0)<=LIMIT+1e-12)))
            for k,metric in enumerate(METRICS):
                check_bounds(op.loc[world,arm,metric],v[:,k])
                if j==0:
                    check_bounds(prior.loc[arm,metric],v[:,k])
                else:
                    check_bounds(pair.loc[world,arm+'_minus_recorded',metric],v[:,k]-curves['recorded',arm][:,k])
        dif=common[world,'F']-common[world,'H']
        for k,metric in enumerate(METRICS):
            check_bounds(pair.loc[world,'F_minus_H_common',metric],dif[:,k])
        superior.append(all(np.all(common[world,a][0,1:]<=LIMIT+1e-12) for a in ('F','H')) and np.quantile(dif[1:,0],.025)>0)
    assert json.loads((TABLES/'verdict.json').read_text())=={
        'worlds':flags,'F_transfers_both':all(flags[w]['F']['saves_within_caps'] for w in WORLDS[1:]),
        'F_over_H_in_all_worlds':all(superior)}
    print('원 구역 배분, 적합 8개, 원 경로 95전이, 중립 12행, 운전 36행, 짝 차이 36행, 기록 조건 및 판정 일치.')


if __name__=='__main__':
    main()
