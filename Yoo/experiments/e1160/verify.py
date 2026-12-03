"""운전 기록 표와 독립적인 날짜 블록 계산에서 잠금 및 뒤 기간 결과를 확인한다."""
import json

import numpy as np
import pandas as pd

from transfer import ARMS, HERE, METRICS, OUT, Q, ROOT, TABLES

LIMIT = np.array([0.05, 1860/432, 720/432])


def independent(group, period, filename):
    saved = []
    for fit in range(113101,113109):
        with (np.load(ROOT/f'e1156/run_{group}_{fit}.npz') as look,
              np.load(ROOT/f'e1158/run_{group}_{fit}.npz') as learned):
            np.testing.assert_array_equal(look['day'],learned['day'])
            panel = learned['panel'][:16]
            start = panel[:1]
            arms = [panel[6:11], panel[11:16], panel[1:6], look['panel'][6:11]]
            saved.append(np.stack([np.concatenate([start,a]) for a in arms]))
            days = look['day']
    raw = np.mean(saved,axis=0)
    with np.load(OUT/filename) as z:
        np.testing.assert_array_equal(days,z['day'])
        np.testing.assert_allclose(raw,z['daily'],atol=1e-10)
    day = (days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
    span = day[-1]+1
    rng = np.random.default_rng(1121)
    means = [raw.mean(axis=2)]
    for _ in range(399):
        starts = rng.integers(span,size=(span+3)//4)
        ix = [(s+j)%span for s in starts for j in range(4)][:span]
        means.append(np.average(raw,axis=2,weights=np.bincount(ix,minlength=span)[day]))
    means = np.stack(means)
    changes = means-means[:,:,:1]
    changes[...,0] *= -100/means[:,:,:1,0]
    for a,arm in enumerate(ARMS):
        folder, name, col = ('e1151','settings.csv','q') if arm=='L' else ('e1139','operating.csv','setting')
        ref = pd.read_csv(HERE.parent/folder/name)
        ref = ref[(ref.period==period)&(ref.arm==arm)].set_index(col)
        np.testing.assert_allclose(changes[0,a,1:],
            ref.loc[list(Q[1:]),['air_pct','nh','nh_minutes','do_minutes']],atol=1e-9)
    return changes


def check():
    cal = independent(3,'held','calibration.npz')
    test = independent(4,'dev_raw','evaluation.npz')
    lock = json.loads((OUT/'locked.json').read_text())
    assert lock == json.loads((HERE/'locked.json').read_text())
    op = pd.read_csv(TABLES/'operating.csv').set_index(['mode','arm','metric'])
    pairs = pd.read_csv(TABLES/'contrasts.csv').set_index(['mode','contrast','metric'])
    verdict = json.loads((TABLES/'verdict.json').read_text())
    for mode in lock:
        selected = {}
        for i,arm in enumerate(ARMS):
            risks = cal[0,i,:,1:] if mode=='point' else np.quantile(cal[1:,i,:,1:],.95,axis=0)
            idx = 0
            for q, risk in enumerate(risks[1:],1):
                if np.any(risk>LIMIT+1e-12):
                    break
                idx = q
            assert Q[idx]==lock[mode][arm]
            selected[arm] = test[:,i,idx]
            assert verdict[mode]['caps'][arm] == bool(np.all(test[0,i,idx,1:]<=LIMIT+1e-12))
            for k,metric in enumerate(METRICS):
                x = test[:,i,idx,k]
                np.testing.assert_allclose(op.loc[(mode,arm,metric),['point','lo','hi']].astype(float),
                    [x[0],*np.quantile(x[1:],[.025,.975])],atol=1e-9)
        for ref in ('N','H','L'):
            for k,metric in enumerate(METRICS):
                x = selected['F'][:,k]-selected[ref][:,k]
                np.testing.assert_allclose(pairs.loc[(mode,'F-'+ref,metric),['point','lo','hi']],
                    [x[0],*np.quantile(x[1:],[.025,.975])],atol=1e-9)
        success = verdict[mode]['caps']['F'] and op.loc[(mode,'F',METRICS[0]),'lo']>0
        add = success and all(verdict[mode]['caps'][a] and pairs.loc[(mode,'F-'+a,METRICS[0]),'lo']>0 for a in ('N','H'))
        assert bool(success)==verdict[mode]['F_saves_within_caps'] and bool(add)==verdict[mode]['F_additional_gain']
    rows=[]
    for a, arm in enumerate(ARMS):
        for k, name in enumerate(METRICS):
            x=test[:,a,1,k]
            rows.append([arm,name,x[0],*np.quantile(x[1:],[.025,.975])])
    pd.DataFrame(rows,columns=['arm','metric','point','lo','hi']).to_csv(TABLES/'diagnostic_q20.csv',index=False)
    print('교정 및 평가의 40개 기존 운전점, 고정 결정 8개, 평가 32행과 짝 차이 24행, 주 판정 일치.')


if __name__ == '__main__':
    check()
