"""Use the original calendar resampling and first-air-crossing convention."""
import json
import importlib.util

import numpy as np
import pandas as pd

from repeat import OUT, SEEDS, RULES, HERE, old
spec = importlib.util.spec_from_file_location("e1121_report", HERE.parent/"e1121/report.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def load(seed, fresh):
    path = OUT/f"dev_{seed}.npz" if fresh else old.OUT/f"dev_raw_{seed}.npz"
    with np.load(path) as z:
        if fresh:
            ids = list(range(len(RULES)))
            assert seed == int(z['seed'])
        else:
            ids = [np.flatnonzero((z['arm']==a)&(z['q']==q)&(z['last']==last)).item() for a,q,last in RULES]
        np.testing.assert_array_equal(z['arm'][ids],[a for a,_,_ in RULES])
        np.testing.assert_array_equal(z['q'][ids],[q for _,q,_ in RULES])
        return z['day'],z['metrics'][ids].reshape(len(RULES),27,5,4).mean(2)


def matched(daily, weights):
    values = np.einsum('bd,rdk->brk',weights,daily)
    change = values-values[:,:1]
    change[:,:,0] *= -100/values[:,0,0,None]
    return {(arm,b):paired.crossing(change[:,[i for i,r in enumerate(RULES) if r[0]==arm]],b)
            for arm in ('F','H','N') for b in paired.BUDGETS}


def run():
    contrasts, operating, fits = [],[],[]
    results = {}
    archive = pd.read_csv(HERE.parent/'e1121/contrasts.csv').query("period=='dev_raw' and last and arm=='F'").set_index(['ref','budget'])
    for group,seeds in [('original',(198,1,2,3,4,5,6)),('new',SEEDS)]:
        panels = []
        for seed in seeds:
            days, daily = load(seed, group=='new')
            if panels:
                np.testing.assert_array_equal(days,prior_days)
            prior_days=days
            panels.append(daily)
            single=matched(daily,np.ones((1,len(days)))/len(days))
            for b in paired.BUDGETS:
                fits.append([group,seed,b,single['H',b][0,1]-single['F',b][0,1]])
        lines = matched(np.mean(panels,axis=0),paired.weights(days))
        cells = []
        for b in paired.BUDGETS:
            for arm in ['F','H','N']:
                v = lines[arm,b]
                meets = bool(np.all(v[0,1:]<=paired.LIMIT) and np.isfinite(v[0,0]))
                for k,name in enumerate(paired.METRICS):
                    operating.append([group,b,arm,name,*paired.summary(v[:,k]),meets])
            for ref in ['H','N']:
                stats=paired.summary(lines[ref,b][:,1]-lines['F',b][:,1])
                contrasts.append([group,b,ref,*stats])
                if group=='original':
                    np.testing.assert_allclose(stats,archive.loc[(ref,b),['point','lo','hi','valid']].to_numpy(float),atol=1e-10)
                if ref=='H':
                    cells.append(stats)
        results[group] = {
            'intervals_containing_zero':sum(int(lo<=0<=hi) for _,lo,hi,n in cells),
            'complete_support':sum(int(n==399) for _,lo,hi,n in cells),
            'F_better':sum(int(lo>0 and n==399) for _,lo,hi,n in cells)>=2,
            'H_better':sum(int(hi<0 and n==399) for _,lo,hi,n in cells)>=2,
        }
    stat=['point','lo','hi','valid']
    for name,rows,cols in [('contrasts',contrasts,['group','budget','reference',*stat]),
                           ('operating',operating,['group','budget','arm','metric',*stat,'meets_limits']),
                           ('fits',fits,['group','seed','budget','H_minus_F'])]:
        pd.DataFrame(rows,columns=cols).to_csv(HERE/f'{name}.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results,flush=True)


if __name__=='__main__':
    run()
