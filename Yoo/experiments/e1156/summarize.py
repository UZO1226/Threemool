"""당일 예측과 날짜 위약을 세 한도 안의 공기 절감으로 비교한다."""
import json
import numpy as np
import pandas as pd
from placebo import FITS,OUT,TABLES,SEEDS
from capacity import capacity,stats

def summarize():
    folds=[];dates=[]
    for group in range(5):
        fits=[]
        for fit in FITS:
            with np.load(OUT/f'run_{group}_{fit}.npz') as z:
                dates_fit=z['day']; fits.append(z['panel'])
        folds.append(np.mean(fits,axis=0));dates.append(dates_fit)
    rows=[];seedrows=[]
    groups=[('early',np.concatenate(dates[:3]),np.concatenate(folds[:3],axis=1))]
    groups+=list(zip(map(str,range(1,6)),dates,folds))
    for period,ds,panel in groups:
        means=np.einsum('bd,adk->bak',stats.weights(ds),panel)
        d=means-means[:,:1]
        d[:,:,0]*=-100/means[:,:1,0]
        # 초과 시간은 15분 단위 관측의 평균이다. 경계에 정확히 놓인
        # 유리수를 부동소수점 덧셈 순서에 따라 위반으로 분류하지 않는다.
        for k in (2,3):
            exact_limit=stats.LIMIT[k-1]
            values=d[:,:,k]
            values[np.abs(values-exact_limit)<1e-12]=exact_limit
        cap=np.stack([capacity(d[:,1+5*i:6+5*i]) for i in range(2+len(SEEDS))])
        gains=cap[2:]-cap[0]
        actual=cap[1]-cap[0]
        med=np.median(gains,axis=0)
        for name,v in [('N',cap[0]),('L',cap[1]),('L-N',actual),('median-N',med),('L-median',actual-med)]:
            rows.append([period,name,*stats.summary(v)[:3]])
        for seed,v in zip(SEEDS,gains):
            seedrows.append([period,seed,*stats.summary(v)[:3]])
        if period=='early':
            low,high=np.min(gains[:,0]),np.max(gains[:,0])
            point=actual[0]
            verdict=dict(real=float(point),minimum=float(low),median=float(med[0]),maximum=float(high),
                         higher=int((gains[:,0]>point).sum()))
            verdict['decision']=('real_above_all' if point>high else 'placebo_reproduces' if
                                 low<=point<=high and point>0 and med[0]>=point/2 else 'unresolved')
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows,columns=['period','rule','point','lo','hi']).to_csv(TABLES/'summary.csv',index=False)
    pd.DataFrame(seedrows,columns=['period','seed','point','lo','hi']).to_csv(TABLES/'seeds.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict)
if __name__=='__main__':
    summarize()
