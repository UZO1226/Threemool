"""Cross-fit distances of archived zone commands to measured operation on other days."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1290_OUT', ROOT / 'e1290'))
MODELS = ('legacy', 'mapped')
ARMS = ('logged', 'uniform', 'fixed', 'rank')
FLOOR = np.array([.01] * 5 + [.1, .1])


def coordinates(flow, state, context):
    total = flow.sum(axis=-1, keepdims=True)
    assert np.all(total > 0) and np.all(flow >= 0)
    cols = [np.log1p(total), flow[..., 1:] / total]
    if context:
        water = np.concatenate([state[..., :1], state[..., 2:].max(axis=-1, keepdims=True)], axis=-1)
        cols.append(np.broadcast_to(water, flow.shape[:-1] + (2,)))
    result = np.concatenate(cols, axis=-1)
    assert np.isfinite(result).all()
    return result


def flatten(x):
    return x.reshape(-1, x.shape[-1])


def distances(x, library):
    library = flatten(library)
    scale = np.maximum(library.std(axis=0), FLOOR[:library.shape[-1]])
    query = flatten(x)
    tree = cKDTree(library / scale)
    result = tree.query(query / scale)[0]
    for i in (0, len(query)//2, len(query)-1):
        direct = np.linalg.norm((library-query[i])/scale, axis=1).min()
        np.testing.assert_allclose(result[i], direct, atol=1e-10)
    return result.reshape(x.shape[:-1])


def smoke():
    flow = np.array([[1.,2.,3.,4.,5.]])
    state = np.ones_like(flow)
    x = coordinates(flow, state, True)
    np.testing.assert_array_equal(distances(x, x), [0.])
    assert distances(coordinates(flow * 2, state, True), x)[0] > 1


def run():
    with np.load(ROOT/'e1287/inputs.npz') as z:
        days, blocks = z['days'], z['blocks']
        observed = z['zone'][:,None,:95]
        state = z['state'][:,None,:95]
    assert len(np.unique(days)) == len(days) == 45
    folds = np.argsort(np.argsort(days)) % 3
    rows, contrasts, cutoffs = [], [], []
    rng = np.random.default_rng(0)
    boot = np.column_stack([rng.choice(ix,(3000,len(ix))) for b in np.unique(blocks)
                            for ix in [np.flatnonzero(blocks == b)]])
    OUT.mkdir(exist_ok=True)
    for model in MODELS:
        with np.load(ROOT/'e1289'/f'{model}.npz') as z:
            np.testing.assert_array_equal(days,z['days'])
            assert list(z['arms']) == ['fixed','rank'] and z['rates'][1] == .01
            fixed, rank = z['flows'][1]
        flows = [observed, .982*observed, fixed, rank]
        for context in (True, False):
            measured = coordinates(observed, state, context)
            rates = np.empty((4,len(days)))
            for fold in range(3):
                test, cal, ref = (folds == (fold + j) % 3 for j in range(3))
                assert (test.sum(), cal.sum(), ref.sum()) == (15,15,15)
                lib = measured[ref]
                threshold = np.quantile(distances(measured[cal], lib), .95)
                cutoffs.append((model,context,fold,threshold))
                for a,(arm,flow) in enumerate(zip(ARMS,flows)):
                    x = coordinates(flow[test], state[test], context)
                    d = distances(x, lib)
                    rates[a,test] = (d > threshold).mean(axis=(1,2))*100
                    rows.extend(zip([model]*15,[context]*15,[fold]*15,[arm]*15,
                                    days[test],rates[a,test], d.mean(axis=(1,2))))
            for a in (2,3):
                delta = rates[a]-rates[1]
                lo,hi = np.quantile(delta[boot].mean(axis=1),[.025,.975])
                contrasts.append((model,context,ARMS[a],*rates.mean(axis=1),delta.mean(),lo,hi,
                                  delta.mean()>=10 and lo>0))
    for name, values, columns in [
        ('daily',rows,'model context fold arm day exceed_pct mean_distance'),
        ('thresholds',cutoffs,'model context fold threshold'),
        ('contrasts',contrasts,'model context arm logged uniform fixed rank delta_pp lo hi pass_gate')
    ]:
        table = pd.DataFrame(values,columns=columns.split())
        table.to_csv(OUT/(name+'.csv'),mode='x',index=False)
        if name == 'contrasts':
            print(table.round(3).to_string(index=False))


if __name__ == '__main__':
    smoke()
    if sys.argv[1:] != ['smoke']:
        run()
