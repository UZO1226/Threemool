"""Count observed one-hour command sequences near distinguishable policy proposals."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1212'))
from sensors import old, allowed_days

OUT = Path(os.environ.get('E1216_OUT',old.root/'e1216'))
TABLES = Path(os.environ.get('E1216_TABLES',HERE))
TOLS = (225,450,900)
ARMS = ('full','frozen','prior','previous')
STARTS = np.arange(1,90,4)


def load_commands(days,seed):
    ref = None
    for world in ('v11','past148'):
        with np.load(old.root/f'e1212/{world}_{seed}.npz') as z:
            np.testing.assert_array_equal(z['arms'],ARMS[:3])
            np.testing.assert_array_equal(z['days'],days)
            assert z['masks'][3]=='measured'
            q = z['commands'][:,3].reshape(3,33,5,95)
        np.testing.assert_allclose(q,np.broadcast_to(q[:,:,:1],q.shape),rtol=0,atol=.03)
        if ref is None:
            ref = q[:,:,0].copy()
        else:
            np.testing.assert_allclose(q[:,:,0],ref,atol=.03,rtol=0)
    return ref


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    days = allowed_days()
    _,records = old.load_development(None)
    air = np.stack([records[d]['air'][:95] for d in days])
    assert np.isfinite(air).all() and (air>=0).all() and (air<=9000).all()
    prev = air[:,np.maximum(0,np.arange(95)-1)]
    nh4 = np.stack([records[d]['state'][STARTS,0] for d in days])
    inside = STARTS[:,None]+np.arange(4)
    actual = air[:,inside]
    cells,margins,gates = [],[],[]
    for seed in range(8):
        q = np.concatenate([load_commands(days,seed),prev[None]])[:,:,inside]
        errors = abs(q-actual)
        extreme = errors.max(-1)
        dest = OUT/f'seed_{seed}.npz'
        tmp = dest.with_suffix('.partial.npz')
        np.savez_compressed(tmp,days=days,starts=STARTS,nh4=nh4,record=actual,proposals=q,arms=ARMS)
        tmp.replace(dest)
        for eps in TOLS:
            for i,arm in enumerate(ARMS):
                margins.append([seed,eps,arm,int((errors[i]<=eps).sum()),errors[i].size,
                                int((extreme[i]<=eps).sum()),extreme[i].size])
            for i in (1,2):
                separate = abs(q[0]-q[i]).max(-1)>2*eps
                passed = []
                for risk,eligible in [('normal',nh4<=4),('above',nh4>4)]:
                    mask = separate & eligible
                    left = mask & (extreme[0]<=eps)
                    right = mask & (extreme[i]<=eps)
                    assert not (left & right).any()
                    counts = [int(x.any(axis=1).sum()) for x in (left,right)]
                    cells.append([seed,eps,ARMS[i],risk,int(eligible.sum()),int(eligible.any(1).sum()),
                                  int(mask.sum()),int(mask.any(1).sum()),int(left.sum()),int(right.sum()),*counts])
                    passed.append(min(counts)>=5)
                gates.append([seed,eps,ARMS[i],*passed,all(passed)])
    c = pd.DataFrame(cells,columns='seed eps comparator state windows dates separated separated_dates full_near cmp_near full_days cmp_days'.split())
    c.to_csv(TABLES/'overlap.csv',index=False)
    pd.DataFrame(margins,columns='seed eps arm steps_near steps hours_near hours'.split()).to_csv(TABLES/'marginal.csv',index=False)
    g = pd.DataFrame(gates,columns='seed eps comparator normal above passed'.split())
    g.to_csv(TABLES/'seeds.csv',index=False)
    print(g.groupby(['comparator','eps'])[['normal','above','passed']].sum())
    print(c[(c.eps==450)&(c.comparator=='frozen')].groupby('state').mean(numeric_only=True).T)


if __name__=='__main__':
    main()
