"""Build daily labels and morning-only features from archived DARROW runs."""
from datetime import date, timedelta
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1096'))
from sweep import ROOT, T, evaluation

OUT = ROOT / 'e1098'


def labels(split):
    daily = []
    for draw in evaluation.DRAWS:
        with np.load(ROOT / f'e1096/{split}_{draw}.npz') as z:
            idx = [list(z['names']).index(k) for k in ('t0.6', 't0.3', '111')]
            m = z['metrics'][idx]
            days = z['day'][::5]
            np.testing.assert_array_equal(z['day'], np.repeat(days, 5))
            np.testing.assert_array_equal(z['member'], np.tile(np.arange(5), len(days)))
            daily.append(T.rules.relative(m, m[-1]).reshape(3, len(days), 5, 4).mean(2))
    return days, np.mean(daily, axis=0).transpose(1, 0, 2)


def morning(row, prev):
    state = row['state'][0]
    ex = row['exo'][0]
    history = [0., 0., 0.] if prev is None else [
        prev['air'][-1]/9000, state[0]-prev['state'][-1,0], state[0]-prev['state'][-4,0]]
    return np.r_[state, ex[0]/1000, ex[1]/10, ex[2:4], ex[4]/50, history]


def observations(days, records):
    rows, missing = [], []
    for d in days:
        prev_day = (date.fromisoformat(d) - timedelta(days=1)).isoformat()
        prev = records.get(prev_day)
        now = morning(records[d], prev)
        missing.append(prev is None)
        if prev is None:
            past = np.tile(now, (7,1))
        else:
            t = np.arange(0,84,12)
            s, e = prev['state'], prev['exo'][t]
            past = np.c_[s[t], e[:,0]/1000, e[:,1]/10, e[:,2:4], e[:,4]/50,
                         prev['air'][np.maximum(0,t-1)]/9000,
                         s[t,0]-s[np.maximum(0,t-1),0], s[t,0]-s[np.maximum(0,t-4),0]]
        rows.append(np.vstack((now,past)))
    return np.stack(rows), np.array(missing)


def summarize(features, missing):
    return np.c_[features[:,0], features[:,1:].mean(1), missing]


def prepare():
    train, dev, env, _ = T.base.world('raw')
    parts = [labels(s) for s in ('train','held','dev_raw')]
    days = np.concatenate([d for d,_ in parts])
    outcomes = np.concatenate([v for _,v in parts])
    rd, refit = labels('dev_refit')
    np.testing.assert_array_equal(days, train + dev if isinstance(train,list) and isinstance(dev,list) else np.r_[train,dev])
    np.testing.assert_array_equal(rd, days[-34:])
    raw, missing = observations(days,env.day_data)
    assert raw.shape==(142,8,13) and np.isfinite(raw).all()
    normalizer=T.new('frozen',0).obs_normalizer
    x=normalizer(raw.reshape(-1,13)).reshape(raw.shape).astype('float32')
    arrays=dict(days=days, raw_obs=raw, missing=missing, raw=summarize(x,missing), outcomes=outcomes, refit=refit)
    for arm in ('frozen','full'):
        feats=[]
        for seed in range(16):
            agent=T.new(arm,seed)
            agent.load(T.OUT/f'seed{seed}'/arm/'240')
            np.testing.assert_array_equal(agent.obs_normalizer.mean,normalizer.mean)
            with torch.no_grad():
                z=agent.fixed_encoder.zs(agent._t(x.reshape(-1,13))).numpy().reshape(142,8,-1)
            feats.append(summarize(z,missing))
        arrays[arm]=np.stack(feats)
    OUT.mkdir(exist_ok=True)
    tmp=OUT/'daily.part.npz'
    np.savez_compressed(tmp,**arrays)
    tmp.replace(OUT/'daily.npz')
    print('142 dates; missing prior day', missing.sum(), '; 16 matched fixed and learned representations')


if __name__=='__main__':
    prepare()
