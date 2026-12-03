"""Check targets, training medians, held-out predictions, scores and seed gates."""
import json
import numpy as np
import pandas as pd
from fidelity import ROOT, OUT, TABLES

def traverse(tree, row):
    node = 0
    while tree['left'][node] != -1:
        col = tree['feature'][node]
        node = tree['left'][node] if row[col] <= tree['threshold'][node] else tree['right'][node]
    return node

def main():
    with np.load(ROOT/'e1212/past148_observations.npz') as z:
        x = z['real'][::5, 1:93]
        days = z['days']
    metrics = pd.read_csv(TABLES/'metrics.csv').set_index(['seed','target','stratum','method'])
    gates = pd.read_csv(TABLES/'gates.csv').set_index(['seed','target'])
    assert len(metrics) == 288 and len(gates) == 24
    assert metrics.index.is_unique and gates.index.is_unique
    for seed in range(8):
        trees = json.loads((OUT/f'trees_{seed}.json').read_text())
        with np.load(ROOT/f'e1212/past148_{seed}.npz') as z:
            actions = z['commands'][:,3,::5,1:93]
        with np.load(ROOT/f'e1216/seed_{seed}.npz') as z:
            p = z['proposals'][:3].reshape(3,33,92)
            np.testing.assert_allclose(actions,p,atol=.03,rtol=0)
        with np.load(OUT/f'seed_{seed}.npz') as z:
            np.testing.assert_equal(z['days'],days[16:])
            np.testing.assert_equal(z['times'],np.arange(1,93))
            np.testing.assert_equal(z['methods'],['zero','constant','nh4','all'])
            np.testing.assert_equal(z['targets'],['full_frozen','full_prior','frozen_prior'])
            preds = z['predictions']
        for k, (target, y) in enumerate(zip(['full_frozen','full_prior','frozen_prior'], [p[0]-p[1],p[0]-p[2],p[1]-p[2]])):
            maes = []
            for m, name in enumerate(['zero','constant','nh4','all']):
                if m >= 2:
                    tree = trees[target][name]
                    train_leaf = np.array([traverse(tree,row) for row in x[:16].reshape(-1,13)])
                    assert len(set(train_leaf)) <= 4
                    for leaf in set(train_leaf):
                        mask = train_leaf == leaf
                        assert mask.sum() == tree['count'][leaf] and mask.sum() >= 24
                        np.testing.assert_allclose(tree['value'][leaf],np.median(y[:16].ravel()[mask]))
                    direct = np.array([tree['value'][traverse(tree,row)] for row in x[16:].reshape(-1,13)]).reshape(17,92)
                else:
                    direct = np.full((17,92),0 if m == 0 else np.median(y[:16]))
                np.testing.assert_allclose(preds[k,m],direct,atol=1e-7,rtol=0)
                err = abs(direct-y[16:])
                maes.append(np.mean([sum(day)/len(day) for day in err]))
                for label,mask in [('overall',np.ones_like(err,dtype=bool)),('above',x[16:,:,0]>4),('normal',x[16:,:,0]<=4)]:
                    vals = err[mask]
                    expected = [sum(any(day) for day in mask), len(vals), np.mean(vals) if len(vals) else np.nan,
                                np.mean(vals<=450) if len(vals) else np.nan]
                    np.testing.assert_allclose(metrics.loc[seed,target,label,name],expected)
            a = maes[1]>0 and maes[2]<=maes[1]/2
            b = maes[2]<=1.1*maes[3]
            np.testing.assert_equal(gates.loc[seed,target].values,[a,b,a and b])
    print('Verified 24 targets, 48 trees with independent leaf routing, 288 metric rows and 24 gates.')

if __name__ == '__main__':
    main()
