import json
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from branch import HERE, RAW, TIMES, EVAL, base
sys.path.insert(0,str(HERE.parent / 'e1145'))
from review_rank import bootstrap, interval


def collect(fits, modes, days):
    panels = []
    for seed in fits:
        with np.load(RAW / f'fit_{seed}.npz') as z:
            np.testing.assert_array_equal(z['day'], days)
            np.testing.assert_array_equal(z['modes'], modes)
            panels.append(z['values'].mean(-1))
    return np.mean(panels,axis=0).transpose(1,0,2)


def report():
    out = Path(os.getenv('E1149_TABLES',HERE))
    out.mkdir(exist_ok=True,parents=True)
    with np.load(base.ROOT/'e1147/predictions.npz') as z:
        days = z['day']
    env,_,_ = base.setup()
    levels = np.array([env.day_data[d]['state'][list(TIMES),0] for d in days]).T
    names = ['last','forest','NH4']
    x = np.concatenate([collect(base.OLD,names[:2],days), levels[None]])
    y = collect(EVAL,['target'],days)[0]
    rho,_ = bootstrap(x,y,days)
    folds = np.array([[np.mean([spearmanr(v[j,ix],y[j,ix]).statistic for j in range(6)])
                       for ix in np.array_split(np.arange(81),3)] for v in x])
    rows = [[n,*interval(r),*f] for n,r,f in zip(names,rho,folds)]
    diff = interval(rho[1]-rho[0])
    rows.append(['forest minus last',*diff,*(folds[1]-folds[0])])
    pd.DataFrame(rows,columns=['condition','point','lo','hi','fold1','fold2','forward']).to_csv(out/'ranks.csv',index=False)
    gates = dict(overall=bool(rho[1,0]>=.39),paired=bool(diff[1]>0),forward=bool(folds[1,2]>=.39))
    gates['advance'] = all(gates.values())
    (out/'verdict.json').write_text(json.dumps(gates,indent=2)+'\n')
    print(rows,gates,flush=True)


if __name__=='__main__':
    report()
