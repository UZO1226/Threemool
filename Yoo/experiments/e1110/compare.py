"""Compare the feasibility horizon on paired initializations and date blocks."""
import json
import numpy as np
import pandas as pd

from discount import CONDITIONS, HERE, OUT, PRIOR, ROUTING, SOURCE, STEPS
from evaluate_budget import correlations, TARGETS

ARMS = ('H90','F90','H50','F50')
CONTRASTS = ('F50-F90','H50-H90','F90-H90','F50-H50','interaction')


def read_condition(c):
    rows = []
    for seed in range(32):
        arrays = []
        for root, mode in [(PRIOR,'prefix_head'),(ROUTING,'feasibility'),(OUT,'head'),(OUT,'feasibility')]:
            with np.load(root/f'seed{seed}/{mode}.npz') as z:
                a = z[c][-1] if root==PRIOR else z[c]
                assert z['steps'].ravel()[-1]==STEPS
                if root==OUT:
                    assert z['gamma'].item()==.5
            arrays.append(a[...,0]-a[...,1])
        rows.append(arrays)
    return np.array(rows).transpose(2,3,0,1)


def measure(x,y,h,ids):
    arms = correlations(x,y,h,ids)[:,:4]
    h90,f90,h50,f50 = np.moveaxis(arms,1,0)
    paired = np.stack((f50-f90,h50-h90,f90-h90,f50-h50,(f50-h50)-(f90-h90)),1)
    return np.concatenate((arms,paired),1)


def main():
    rng = np.random.default_rng(1110)
    si = rng.integers(32,size=(10000,32))
    blocks = ((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    rows, seeds = [], []
    for c in CONDITIONS:
        with np.load(SOURCE/f'{c}.npz') as z:
            y,h = np.stack([z[k] for k in TARGETS],-1),z['state'][...,0]
        x = read_condition(c)
        vals = measure(x,y,h,np.arange(135))
        days = np.stack([measure(x,y,h,(5*b[:,None]+np.arange(5)).ravel()).mean(0) for b in blocks])
        for i,name in enumerate((*ARMS,*CONTRASTS)):
            for j,target in enumerate(TARGETS):
                v = vals[:,i,j]
                base = dict(condition=c,target=target,arm=name)
                slo,shi = np.quantile(v[si].mean(1),[.025,.975])
                dlo,dhi = np.quantile(days[:,i,j],[.025,.975])
                rows.append(dict(**base,mean=v.mean(),positive=int((v>0).sum()),seed_lo=slo,seed_hi=shi,
                                 day_lo=dlo,day_hi=dhi))
                seeds.extend(dict(**base,seed=n,partial=w) for n,w in enumerate(v))
    s = pd.DataFrame(rows)
    main_contrast = s[s.arm=='F50-F90']
    pos = int((main_contrast.seed_lo>0).sum())
    neg = int((main_contrast.seed_hi<0).sum())
    late = s.query("arm=='F50' and condition!='held' and target=='daily'")
    assert len(late)==2
    entry = int(((late['mean']>=.10)&(late.day_lo>0)).sum())
    verdict = dict(improved_cells=pos,worsened_cells=neg,improved=pos>=5,worsened=neg>=5,
                   eligible_late_cells=entry,policy_candidate=entry==2)
    s.to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(seeds).to_csv(HERE/'seeds.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':
    main()
