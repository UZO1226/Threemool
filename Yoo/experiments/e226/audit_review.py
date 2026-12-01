from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe as p
root=Path('/home/jio/fcsrl_src/results')
p.torch.set_num_threads(1)
p.h.base.DeviceConfig().select_device(-1)
rows=[]
for w in ('raw','refit'):
    x,yt,dt,_=p.samples(root,w,'fit')
    v,yv,dv,_=p.samples(root,w,'base')
    for arm,seed in [('NH4',-1),('raw',-1),('no_diffs',-1)]+[('raw_full',i) for i in range(8)]:
        a,b={'NH4':(x[:,:1],v[:,:1]),'no_diffs':(x[:,:11],v[:,:11])}.get(arm,(x,v))
        if arm=='raw_full':
            emb=p.representations(np.vstack([x,v]),'full',seed)
            a,b=np.c_[a,emb[:len(a)]],np.c_[b,emb[len(a):]]
        for key,y in yt.items():
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
            model.fit(a.astype(float),y)
            t=model.predict_proba(a.astype(float))[:,1]
            pred=model.predict_proba(b.astype(float))[:,1]
            thresh=np.quantile(t,.70)
            rows.append(dict(world=w,label=key,arm=arm,seed=seed,auc=roc_auc_score(yv[key],pred),fit_positive=y.mean(),dev_positive=yv[key].mean(),threshold=thresh,fit_rate=(t>=thresh).mean(),dev_rate=(pred>=thresh).mean(),fit_med=np.median(t),dev_med=np.median(pred)))
frame=pd.DataFrame(rows)
frame.to_csv(Path(__file__).with_name('audit_probes.csv'),index=False)
print(frame.groupby(['world','label','arm'])[['auc','fit_positive','dev_positive','fit_rate','dev_rate']].mean().round(4))
s=pd.read_csv(root/'e226/paired.csv').query("head=='linear' and stream=='base'").copy()
d=s.pivot(index='seed',columns=['world','label'],values='learned')-s.pivot(index='seed',columns=['world','label'],values='frozen')
print(d.ge(.02).sum(),d.ge(.02).all(axis=1).sum(),d.gt(0).all(axis=1).sum())
