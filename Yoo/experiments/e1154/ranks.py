"""묶음별 날짜 순위와 같은 날짜 재표집에 대한 짝 차이를 계산한다."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from neutral import FITS, OUT, TABLES, ARMS


def evaluate():
    rows = []
    for fold in range(3):
        parts = []
        for fit in FITS:
            with np.load(OUT / f'{fit}_{fold}.npz') as z:
                np.testing.assert_array_equal(np.diff(z['day'].astype('datetime64[D]')).astype(int), 1)
                parts.append(np.concatenate([z['score'], z['target'][None]]).mean(-1))
        series = np.mean(parts, axis=0)
        starts = np.random.default_rng(1121).integers(27, size=(399,7,1))
        draws = np.vstack([np.arange(27), ((starts+np.arange(4))%27).reshape(399,-1)[:,:27]])
        ranks = rankdata(series[:,:,draws], axis=-1)
        ranks -= ranks.mean(-1, keepdims=True)
        ranks /= np.linalg.norm(ranks, axis=-1, keepdims=True)
        rho = (ranks[:-1] * ranks[-1]).sum(-1)
        assert np.isfinite(rho).all()
        conditions = dict(zip(ARMS,rho))
        for arm in ('old','level'):
            conditions['excluded-'+arm] = conditions['excluded'] - conditions[arm]
        for name, values in conditions.items():
            results = {'mean6':values.mean(0), 'last5':values[1:].mean(0)}
            results.update({str(j+1):v for j,v in enumerate(values)})
            for window, result in results.items():
                lo, hi = np.quantile(result[1:], [.025,.975])
                rows.append([fold+1,name,window,result[0],lo,hi])
                if (fold,name,window) == (1,'excluded','mean6'):
                    verdict = dict(point=result[0],lo=lo,hi=hi,
                                   direction='negative' if hi<0 else 'positive' if lo>0 else 'uncertain')
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows,columns=['block','rule','window','point','lo','hi']).to_csv(TABLES/'ranks.csv', index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict, indent=2)+'\n')
    print(verdict)


if __name__ == '__main__':
    evaluate()
