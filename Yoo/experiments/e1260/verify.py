"""Reconstruct air, threshold counts and within-fold rank statistics from saved trajectories."""
import csv
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from simulate import dates, experiment, out, worlds


def read(name):
    with (out / name).open() as stream:
        return list(csv.DictReader(stream))


days = dates()[0]
blocks = np.array_split(np.arange(len(days)), 5)
ops, aucs = read('operations.csv'), read('blocks.csv')
with np.load(out / 'locked.npz') as frozen:
    np.testing.assert_array_equal(frozen['days'], days)
    for world in worlds:
        with np.load(out / f'{world}.npz') as new, np.load(experiment.root / 'e1258' / f'{world}_A.npz') as old:
            a, b = old['trace'], new['trace']
            np.testing.assert_array_equal(a[:, :24], b[:, :24])
            def totals(v):
                return np.c_[v[:, :, 0].sum(1)/4, 15*np.count_nonzero(v[:, :, 1]>4, axis=1),
                             15*np.count_nonzero(v[:, :, 2]>2, axis=1)]
            delta = totals(b) - totals(a)
            y = (delta[:, 0]<0) & (delta[:, 1]<=0) & (delta[:, 2]<=0)
            keep = np.repeat(frozen['blocks'] > 0, 5)
            for row in [r for r in ops if r['world']==world]:
                name = row['method']
                p = (frozen[f'{world}_{name}'].ravel() if name not in ('A','always_switch')
                     else np.full(len(a), float(name=='always_switch')))
                if name not in ('A', 'always_switch'):
                    other, = set(worlds) - {world}
                    with np.load(out / f'{other}.npz') as src, np.load(experiment.root / 'e1258' / f'{other}_A.npz') as src_base:
                        d = totals(src['trace']) - totals(src_base['trace'])
                        truth = (d[:, 0] < 0) & (d[:, 1:] <= 0).all(1)
                        train_x = src[name].astype('float64')
                    for fold in range(1, 5):
                        past = np.repeat(frozen['blocks'] < fold, 5)
                        current = np.repeat(frozen['blocks'] == fold, 5)
                        x = train_x[past]
                        if np.unique(truth[past]).size < 2:
                            expected = truth[past][0]
                        else:
                            center, scale = x.mean(0), x.std(0)
                            scale[scale < 1e-12] = 1
                            # Match the original float32 two-step scaler rounding.
                            def transform(a):
                                a = a.astype(np.float32)
                                a -= center
                                a /= scale
                                return a
                            m = LogisticRegression(max_iter=2000).fit(transform(x), truth[past])
                            expected = m.predict_proba(transform(new[name][current]))[:, 1]
                        np.testing.assert_allclose(p[current], expected, rtol=0, atol=2e-4)
                use = p >= .5
                chosen = np.where(use[keep,None,None], b[keep], a[keep])
                assert use[keep].sum()==int(row['switches'])
                np.testing.assert_allclose(totals(chosen).mean(0),
                                           [float(row[k]) for k in ('air','nh4_minutes','do_minutes')])
                for r in [r for r in aucs if r['world']==world and r['method']==name]:
                    mask = np.repeat(frozen['blocks']==int(r['block']), 5)
                    ys = y[mask]
                    n = ys.sum()
                    assert n==int(r['positives'])
                    if 0<n<len(ys):
                        auc = (rankdata(p[mask])[ys].sum()-n*(n+1)/2)/(n*(len(ys)-n))
                        np.testing.assert_allclose(auc, float(r['auc']))
                    else:
                        assert np.isnan(float(r['auc']))
print('All 12 operating rows and 48 fold rows replicated from paired traces and locked probabilities.')
