import json
import numpy as np
import pandas as pd
from excluded import HERE,RAW,TABLES,ROOT,FITS
import sys
sys.path.insert(0,str(HERE.parent/'e1152'))
from capacity import capacity,stats


def data():
    fits=[]
    for fit in FITS:
        with np.load(ROOT/f'e1144/controls_{fit}.npz') as z:
            controls,days=z['curves'],z['day']
        folds=[]
        for fold,ix in enumerate(np.array_split(np.arange(81),3)):
            arms=[controls[fold][:,ix].mean(2)]
            for path in (ROOT/f'e1152/eval_{fit}_{fold}.npz',RAW/f'eval_{fit}_{fold}.npz'):
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['day'],days[ix])
                    arms.append(z['metrics'].reshape(5,27,5,4).mean(2))
            folds.append(np.concatenate(arms))
        fits.append(np.concatenate(folds,axis=1))
    return days,np.mean(fits,axis=0)


def report():
    days,panel=data()
    rows=[]
    secondary=[]
    for group,ix in [('all',np.arange(81)),*[(str(i+1),a) for i,a in enumerate(np.array_split(np.arange(81),3))]]:
        v=np.einsum('bd,adk->bak',stats.weights(days[ix]),panel[:,ix])
        curve=v-v[:,:1]
        curve[:,:,0]*=-100/v[:,0:1,0]
        sets={}
        for j,name in enumerate(('N','old','excluded')):
            sets[name]=curve[:,1+j*5:6+j*5]
        caps={k:capacity(c) for k,c in sets.items()}
        for baseline in ('N','old'):
            caps['excluded-'+baseline]=caps['excluded']-caps[baseline]
        for name,samples in caps.items():
            s=stats.summary(samples)
            rows.append([group,name,*s])
            if group=='all' and name=='excluded-N':
                verdict=dict(point=float(s[0]),lo=float(s[1]),hi=float(s[2]),passed=bool(s[0]>0 and s[1]>0))
        for b in (1.,1.5):
            diff=stats.crossing(sets['N'],b)-stats.crossing(sets['excluded'],b)
            for k,m in enumerate(stats.METRICS[1:],1):
                secondary.append([group,b,m,*stats.summary(diff[:,k])])
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows,columns=['block','arm','point','lo','hi','valid']).to_csv(TABLES/'capacity.csv',index=False)
    pd.DataFrame(secondary,columns=['block','budget','metric','point','lo','hi','valid']).to_csv(TABLES/'matched.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':
    report()
