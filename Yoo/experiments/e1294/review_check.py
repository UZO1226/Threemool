"""Rebuild recorded-cut context and the post-selection flow contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
root = Path('/home/jio/fcsrl_src/results')
with np.load(root/'e1287/inputs.npz') as z:
    idx = np.argsort(z['days'])[:44]
    dates = list(z['days'][idx])
    w = z['state'][idx]
    f = z['zone'][idx].sum(-1)
nh,do = w[...,0],w[...,2:].max(-1)
windows = pd.read_csv(root/'e1294/windows.csv')
parts,levels = [],[]
for r in windows.itertuples():
    c,s,t = dates.index(r.cut_day),dates.index(r.stable_day),r.slot
    step = f[c,t:t+4]-f[s,t:t+4]
    def rate(d):
        return 100*(f[d,t+1:t+4].mean()/f[d,t-1]-1)
    parts.append([r.pair,*step,rate(c)-rate(s)])
    for arm,d in [('cut',c),('stable',s)]:
        levels.append((r.pair,t,arm,nh[d,t],do[d,t],nh[d,t+1:t+5].max(),do[d,t+1:t+5].max()))
level=pd.DataFrame(levels,columns='pair slot arm initial_nh initial_do peak_nh peak_do'.split())
level.to_csv(Path(__file__).with_name('review_levels.csv'),index=False)
print(level.groupby('arm').agg({'initial_nh':['median','max'],'initial_do':['median','max'],'peak_nh':'max','peak_do':'max'}))
print('before noon',sum(windows.slot<48))
group=pd.DataFrame(parts,columns='pair flow0 flow1 flow2 flow3 after_rate'.split()).groupby('pair').mean()
ids=np.random.default_rng(0).integers(len(group),size=(3000,len(group)))
lo,hi=np.quantile(group.values[ids].mean(1),[.025,.975],axis=0)
flow=pd.DataFrame({'metric':group.columns,'mean':group.mean().values,'lo':lo,'hi':hi})
flow.to_csv(Path(__file__).with_name('review_flow.csv'),index=False)
print(flow.to_string(index=False))
t=np.arange(4,92)
ratio=f[:,t]/f[:,t-1]
cut=(ratio>=.9-1e-12)&(ratio<=.98+1e-12)
cross=np.maximum.reduce([nh[:,t+j] for j in range(1,5)])>4
for group,mask in [('cut',cut),('other',~cut),('all',np.ones_like(cut))]:
    print(group,mask.sum(),np.median(nh[:,t][mask]),(nh[:,t][mask]>2).mean(),cross[mask].sum(),cross[mask].mean())
