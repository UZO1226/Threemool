"""Compare proposal distances within and across seed groups."""
from itertools import combinations, permutations
from pathlib import Path
import numpy as np

def main():
    actions = []
    for seed in range(8):
        with np.load(f'/home/jio/fcsrl_src/results/e1216/seed_{seed}.npz') as z:
            actions.append(z['proposals'][:2,16:].reshape(2,-1))
    full, frozen = np.stack(actions,axis=1)
    d = full - frozen
    pairs = list(combinations(range(8),2))
    correlations = [np.corrcoef(d[i],d[j])[0,1] for i,j in pairs]
    for name,a,b,idx in [('paired',full,frozen,[(i,i) for i in range(8)]),
                         ('within_full',full,full,pairs),('within_frozen',frozen,frozen,pairs),
                         ('unpaired',full,frozen,list(permutations(range(8),2)))]:
        print(name,len(idx),np.mean([abs(a[i]-b[j]).mean() for i,j in idx]))
    print('seed means',d.mean(1))
    print('correlations mean min max',np.mean(correlations),min(correlations),max(correlations))
    print('seed average signed and absolute',d.mean(),abs(d.mean(0)).mean())

if __name__=='__main__':
    main()
