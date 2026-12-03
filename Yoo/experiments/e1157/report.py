"""두 기간의 자기 신호 및 자기 위약 운전 결과를 날짜별로 짝짓는다."""
import json
import numpy as np
import pandas as pd
from feasibility import FITS,SEEDS,OUT,TABLES,capacity,stats

def summarize():
    rows=[];seeds=[]
    passed={name:[] for name in ('F-PF','H-PH','F-H','interaction')}
    for group in (3,4):
        panels=[]
        for fit in FITS:
            with np.load(OUT/f'run_{group}_{fit}.npz') as z:
                days=z['day'];panels.append(z['panel'])
        v=np.einsum('bd,adk->bak',stats.weights(days),np.mean(panels,axis=0))
        d=v-v[:,:1];d[:,:,0]*=-100/v[:,:1,0]
        for k in (2,3):
            a=d[:,:,k];lim=stats.LIMIT[k-1];a[np.abs(a-lim)<1e-12]=lim
        c=np.array([capacity(d[:,i:i+5]) for i in range(1,d.shape[1],5)])
        n,f,h=c[0],c[1],c[22]
        pf,ph=c[2:22],c[23:43]
        fm,hm=np.median(pf,axis=0),np.median(ph,axis=0)
        vals={'F-N':f-n,'H-N':h-n,'PF-N':fm-n,'PH-N':hm-n,'F-PF':f-fm,'H-PH':h-hm,
              'F-H':f-h,'interaction':(f-fm)-(h-hm)}
        for key,x in vals.items():
            rows.append([group+1,key,*stats.summary(x)])
            if key in passed:passed[key].append(bool(rows[-1][3]>0))
        for i,seed in enumerate(SEEDS):
            seeds.append([group+1,seed,pf[i,0]-n[0],ph[i,0]-n[0]])
    verdict={'positive_lower_bounds':passed,'F_periods_supported':sum(passed['F-PF']),
             'representation_supported':all(passed['F-H']+passed['interaction'])}
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=['period','contrast','point','lo','hi','valid']).to_csv(TABLES/'contrasts.csv',index=False)
    pd.DataFrame(seeds,columns=['period','seed','PF_minus_N','PH_minus_N']).to_csv(TABLES/'donors.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict)
if __name__=='__main__':
    summarize()
