"""156회차의 수치 경계와 비교군을 같은 날짜 재표집으로 검산한다."""
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import FITS,OUT,SEEDS,capacity,stats
from placebo import ROOT,QS,base
HERE=Path(__file__).resolve().parent

def curves(days,panel):
    v=np.einsum('bd,adk->bak',stats.weights(days),panel)
    d=v-v[:,:1]
    d[:,:,0]*=-100/v[:,:1,0]
    return d

def snap(d):
    d=d.copy()
    for k in (2,3):
        x=d[:,:,k]
        x[np.abs(x-stats.LIMIT[k-1])<1e-12]=stats.LIMIT[k-1]
    return d

def caps(d):
    return np.stack([capacity(d[:,i:i+5]) for i in range(1,d.shape[1],5)])

def run():
    panels=[];groups=[];fhrows=[];rows=[]
    for g in range(5):
        parts=[];fh=[]
        for fit in FITS:
            with np.load(OUT/f'run_{g}_{fit}.npz') as z:
                days=z['day']; panel=z['panel'];parts.append(panel)
                if g>=3:
                    p=('held','dev_raw')[g-3]
                    with np.load(ROOT/f'e1139/{p}_{fit}.npz') as raw:
                        np.testing.assert_array_equal(raw['day'],days)
                        assert raw['digest']==z['digest']
                        ids=[np.flatnonzero(raw['arm']=='B').item()]+[np.flatnonzero((raw['arm']==a)&(raw['setting']==q)).item() for a in ('N','F','H') for q in QS]
                        m=base.REF.metrics(raw['trace'][ids]).reshape(16,27,5,4).mean(2)
                        np.testing.assert_array_equal(panel[:6],m[:6])
                        fh.append(np.concatenate([m,panel[6:]]))
        groups.append(days);panels.append(np.mean(parts,0))
        if fh:
            c=caps(snap(curves(days,np.mean(fh,0))))
            med=np.median(c[4:],axis=0)
            for k,v in [('F-P',c[1]-med),('H-P',c[2]-med),('F-H',c[1]-c[2]),('F-N',c[1]-c[0]),('H-N',c[2]-c[0]),('L-F',c[3]-c[1]),('L-H',c[3]-c[2])]:
                fhrows.append([g+1,k,*stats.summary(v)])
    d=curves(np.concatenate(groups[:3]),np.concatenate(panels[:3],axis=1))
    for kind,delta in [('raw',d),('snap',snap(d))]:
        c=caps(delta);g=c[2:]-c[0];a=c[1]-c[0]
        med=np.median(g,0)
        rows.append([kind,'actual',*stats.summary(a)])
        for name,v in [('min',g.min(0)),('median',med),('max',g.max(0)),('L-median',a-med),('L-max',a-g.max(0))]:
            rows.append([kind,name,*stats.summary(v)])
        print(kind,'L exceeds maximum',int((a[1:]>g[:,1:].max(0)).sum()),'of 399; placebo above N',(g[:,0]>0).sum())
    at=np.array([stats.crossing(d[:,i:i+5],1.5) for i in range(1,d.shape[1],5)])
    for k,name in [(1,'NH4'),(2,'NH_minutes')]:
        dif=at[0,:,k]-np.median(at[2:,:,k],axis=0)
        rows.append(['matched_1.5',name,*stats.summary(dif)])
    pd.DataFrame(rows,columns=['analysis','contrast','point','lo','hi','valid']).to_csv(HERE/'review_checks.csv',index=False)
    pd.DataFrame(fhrows,columns=['period','contrast','point','lo','hi','valid']).to_csv(HERE/'review_fh.csv',index=False)
if __name__=='__main__':
    run()
