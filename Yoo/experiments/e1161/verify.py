"""하루 전체 경로를 섞어 기대 공기와 수질, 날짜별 짝 구간을 독립 계산한다."""
import json
import numpy as np
import pandas as pd

from mixture import HERE, OUT, TABLES, ROOT, ARMS, METRICS, stats


def bootstrap_days(dates):
    offsets=(dates-dates[0]).astype(int)
    span=offsets[-1]+1
    rng=np.random.default_rng(1121)
    yield np.ones(len(dates))
    for _ in range(399):
        starts=rng.integers(span,size=(span+3)//4)
        sample=[(s+j)%span for s in starts for j in range(4)][:span]
        yield np.bincount(sample,minlength=span)[offsets]


def audit():
    locked=json.loads((OUT/'locked.json').read_text())
    assert locked==json.loads((HERE/'locked.json').read_text())
    sim=pd.read_csv(OUT/'seed_probabilities.csv').set_index(['seed','arm'])
    ref=pd.read_csv(HERE.parent/'e1160/review_seeds.csv').query('draws==399').set_index(['seed','arm'])
    assert len(sim)==len(ref)==2004
    np.testing.assert_allclose(sim[list(METRICS[1:])],ref[['nh_upper','nh_min_upper','do_min_upper']])
    upper=sim[list(METRICS[1:])].to_numpy()
    lo,hi=np.zeros(len(sim)),np.ones(len(sim))
    for _ in range(50):
        mid=(lo+hi)/2
        ok=np.all(mid[:,None]*upper<=stats.LIMIT,axis=1)
        lo=np.where(ok,mid,lo)
        hi=np.where(ok,hi,mid)
    np.testing.assert_allclose(sim.partial,lo,atol=2e-14)
    np.testing.assert_array_equal(sim.binary,(ref.chosen_q>0))
    for arm in ARMS:
        assert abs(sim.loc[(1121,arm),'partial']-locked[arm]['partial'])<1e-12
    with np.load(ROOT/'e1160/evaluation.npz') as z:
        daily=z['daily'][:,0:2]
        days=z['day'].astype('datetime64[D]')
    ops=pd.read_csv(TABLES/'operating.csv').set_index(['mode','arm','metric'])
    pairs=pd.read_csv(TABLES/'contrasts.csv').set_index(['contrast','metric'])
    curves={}
    for i,arm in enumerate(ARMS):
        modes=dict(locked[arm])
        if i<2:
            modes['common']=min(locked['F']['partial'],locked['H']['partial'])
        for mode,p in modes.items():
            neutral,active=daily[i]
            expected=(1-p)*neutral+p*active
            rows=[]
            for weights in bootstrap_days(days):
                base=np.average(neutral,weights=weights,axis=0)
                delta=np.average(expected,weights=weights,axis=0)-base
                delta[0]*=-100/base[0]
                rows.append(delta)
            values=np.array(rows)
            curves[arm,mode]=values
            for k,m in enumerate(METRICS):
                x=values[:,k]
                np.testing.assert_allclose(ops.loc[(mode,arm,m),['point','lo','hi','upper95']],
                    [x[0],*np.quantile(x[1:],[.025,.975,.95])],atol=2e-10)
    contrasts={a+'_partial_minus_binary':curves[a,'partial']-curves[a,'binary'] for a in ARMS}
    for mode in ('partial','common'):
        contrasts['F_minus_H_'+mode]=curves['F',mode]-curves['H',mode]
    for pair,diff in contrasts.items():
        for k,m in enumerate(METRICS):
            x=diff[:,k]
            np.testing.assert_allclose(pairs.loc[(pair,m),['point','lo','hi']],
                [x[0],*np.quantile(x[1:],[.025,.975])],atol=2e-10)
    def safe(arm,mode):
        return np.all(curves[arm,mode][0,1:]<=stats.LIMIT+1e-12)
    primary=all(safe(a,'partial') and np.quantile(contrasts[a+'_partial_minus_binary'][1:,0],.025)>0 for a in ('H','N'))
    extra=all(safe(a,'common') for a in ('F','H')) and np.quantile(contrasts['F_minus_H_common'][1:,0],.025)>0
    assert json.loads((TABLES/'verdict.json').read_text())=={
        'H_N_both_improve_within_caps':bool(primary),'F_over_H_common_exposure':bool(extra)}
    print('2004개 교정 확률, 원자료 기대 경로, 운전 40행, 짝 비교 24행과 두 판정 일치.')

if __name__=='__main__':
    audit()
