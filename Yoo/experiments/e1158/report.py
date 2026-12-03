"""같은 공정에서 농도 조건을 붙인 대조와 뺀 대조를 함께 읽는다."""
import json
import numpy as np
import pandas as pd
from conditional import FITS,SEEDS,ARMS,MODES,OUT,TABLES
from feasibility import capacity,stats

def summarize():
    rows=[];details=[];support=[]
    passed={k:[] for k in ('F-CF','H-CH','F-H','interaction')}
    for group in (3,4):
        panels=[];out=[]
        for fit in FITS:
            with np.load(OUT/f'run_{group}_{fit}.npz') as z:
                days=z['day'];panels.append(z['panel']);out.append(z['outside'])
        mean=np.einsum('bd,adk->bak',stats.weights(days),np.mean(panels,axis=0))
        delta=mean-mean[:,:1];delta[:,:,0]*=-100/mean[:,:1,0]
        for k in (2,3):
            limit=stats.LIMIT[k-1];x=delta[:,:,k];x[np.abs(x-limit)<1e-12]=limit
        caps=np.stack([capacity(delta[:,i:i+5]) for i in range(1,delta.shape[1],5)])
        n,f,h=caps[:3];controls=caps[3:].reshape(2,2,20,-1)
        median=np.median(controls,axis=2)
        vals={'F-N':f-n,'H-N':h-n,'F-H':f-h}
        for a,(arm,actual) in enumerate(zip(ARMS,(f,h))):
            u,c=median[a]
            vals.update({arm+'-C'+arm:actual-c,arm+'-U'+arm:actual-u,'C'+arm+'-U'+arm:c-u,'C'+arm+'-N':c-n})
            for m,mode in enumerate(MODES):
                for i,seed in enumerate(SEEDS):
                    details.append([group+1,arm,mode,seed,controls[a,m,i,0]-n[0]])
                support.append([group+1,arm,mode,np.mean(np.array(out)[:,a,m])/(135*6)])
        vals['interaction']=vals['F-CF']-vals['H-CH']
        for k,v in vals.items():
            s=stats.summary(v);rows.append([group+1,k,*s])
            if k in passed:passed[k].append(bool(s[1]>0))
    verdict=dict(positive_lower_bounds=passed,F_periods_supported=sum(passed['F-CF']),
                 representation_supported=all(passed['F-H']+passed['interaction']))
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=['period','contrast','point','lo','hi','valid']).to_csv(TABLES/'contrasts.csv',index=False)
    pd.DataFrame(details,columns=['period','arm','mode','seed','gain']).to_csv(TABLES/'seeds.csv',index=False)
    pd.DataFrame(support,columns=['period','arm','mode','outside_fraction']).to_csv(TABLES/'support.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict)
if __name__=='__main__':
    summarize()
