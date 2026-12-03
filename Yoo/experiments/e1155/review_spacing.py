"""같은 날짜와 같은 주변 시점 빈도에서 두 번의 연속 감량을 띄운 감량과 비교한다."""
import numpy as np
import pandas as pd
from compare import FITS,ROOT,HERE,stats
panels=[]
for fit in FITS:
    with np.load(ROOT/f'e1143/fit_{fit}.npz') as z:
        days=z['day']
        lib=z['metrics'].reshape(64,81,5,4).mean(2)
        near=[];far=[]
        for a in range(5):
            for b in range(a+2,5):
                adj=[(a,a+1),(b,b+1)]
                sep=[(a,b),(a+1,b+1)]
                assert sorted(sum(map(list,adj),[]))==sorted(sum(map(list,sep),[]))
                for patterns,store in [(adj,near),(sep,far)]:
                    store.extend(lib[(1<<x)+(1<<y)] for x,y in patterns)
        panels.append(np.stack([lib[0],np.mean(near,0),np.mean(far,0)]))
panel=np.mean(panels,axis=0)
out=[]
for name,idx in [('all',np.arange(81)),*[(str(i+1),s) for i,s in enumerate(np.array_split(np.arange(81),3))]]:
    v=np.einsum('bd,adk->bak',stats.weights(days[idx]),panel[:,idx])
    gain=v[:,1]-v[:,2]
    gain[:,0]*=100/v[:,0,0]
    for key,s in zip(['extra_air_saved_pct_far','nh_lower_far','nh_minutes_lower_far','do_minutes_lower_far'],gain.T):
        out.append([name,key,*stats.summary(s)])
pd.DataFrame(out,columns=['period','contrast','point','lo','hi','valid']).to_csv(HERE/'review_spacing.csv',index=False)
