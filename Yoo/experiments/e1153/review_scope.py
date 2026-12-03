"""날짜 묶음과 한도 선택에 따른 e1153의 심사 수치를 재계산한다."""
from report_excluded import data, stats, HERE
from verify_excluded import best, LIMIT
import numpy as np
import pandas as pd

dates,panel=data()
rows=[]
def curves(idx):
    means=np.einsum('bd,adk->bak',stats.weights(dates[idx]),panel[:,idx])
    v=means-means[:,:1]
    v[:,:,0]*=-100/means[:,:1,0]
    return v[:,1:6],v[:,11:]
def add(name,samples):
    rows.append([name,*stats.summary(samples)])
for i,h in enumerate(np.array_split(np.arange(81),3)):
    n,l=curves(np.setdiff1d(np.arange(81),h))
    add(f'omit_{i+1}',best(l)-best(n))
n,l=curves(np.arange(81))
for cap in (.03,.04,.05,.055,.06,.07):
    LIMIT[0]=cap
    add(f'cap_{cap}',best(l)-best(n))
LIMIT[0]=.05
for b in (.75,1.,1.25,1.5,2.):
    d=stats.crossing(n,b)-stats.crossing(l,b)
    add(f'nh_{b}',d[:,1])
    add(f'minutes_{b}',d[:,2])
def discrete(s):
    return np.maximum(0,np.where((s[:,:,1:]<=LIMIT).all(-1),s[:,:,0],0).max(1))
add('discrete',discrete(l)-discrete(n))
pd.DataFrame(rows,columns=['check','point','lo','hi','valid']).to_csv(HERE/'review_scope.csv',index=False)

# 개별 공정 적합의 점추정을 자료 라이브러리에서 별도로 꺼낸다.
from excluded import FITS,ROOT
individual=[]
for fit in FITS:
    parts=[]
    with np.load(ROOT/f'e1144/controls_{fit}.npz') as controls:
        for fold,h in enumerate(np.array_split(np.arange(81),3)):
            with np.load(ROOT/f'e1153/eval_{fit}_{fold}.npz') as saved:
                parts.append(np.concatenate([controls['curves'][fold][:,h].mean(2),
                    saved['metrics'].reshape(5,27,5,4).mean(2)],axis=0))
    m=np.concatenate(parts,axis=1).mean(1)
    v=m-m[:1]
    v[:,0]*=-100/m[0,0]
    cap_n=best(v[None,1:6]).item()
    cap_l=best(v[None,6:11]).item()
    individual.append([fit,cap_n,cap_l,cap_l-cap_n])
pd.DataFrame(individual,columns=['fit','N','excluded','difference']).to_csv(HERE/'review_fits.csv',index=False)
