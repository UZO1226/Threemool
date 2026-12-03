"""기간별 순위 이득 및 공기 절감 차이를 같은 기간끼리 짝짓는다."""
import itertools
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import sys
from periods import HERE,ROOT,OUT,TABLES,FITS,PERIODS
import matched
sys.path.insert(0,str(HERE.parent/'e1154'))
from review_blend import series
sys.path.insert(0,str(HERE.parent/'e1152'))
from capacity import capacity,stats

def intervals(days,arr):
    offsets=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
    length=offsets[-1]+1
    starts=np.random.default_rng(1121).integers(length,size=(399,(length+3)//4,1))
    blocks=((starts+np.arange(4))%length).reshape(399,-1)[:,:length]
    lookup=dict(zip(offsets,range(len(days))))
    samples=[np.arange(len(days))]+[np.array([lookup[i] for i in block if i in lookup]) for block in blocks]
    contrasts=[]
    for ix in samples:
        r=rankdata(arr[:,:,ix],axis=-1)
        r-=r.mean(-1,keepdims=True)
        r/=np.linalg.norm(r,axis=-1,keepdims=True)
        rho=(r[:-1]*r[-1]).sum(-1).mean(1)
        contrasts.append([rho[2]-rho[0],rho[2]-rho[1]])
    assert np.isfinite(contrasts).all()
    return [stats.summary(v)[:3] for v in np.array(contrasts).T]

def later(period):
    parts=[]
    days,panel=matched.load_period(period)
    for fit in FITS:
        with np.load(OUT/f'{period}_{fit}.npz') as z:
            np.testing.assert_array_equal(z['day'],days)
            parts.append(np.concatenate((z['score'],z['target'][None])).mean(-1))
    v=np.einsum('bd,adk->bak',stats.weights(days),panel)
    delta=v-v[:,:1]
    delta[:,:,0]*=-100/v[:,:1,0]
    diff=capacity(delta[:,-5:])-capacity(delta[:,1:6])
    return days,np.mean(parts,axis=0),stats.summary(diff)[:3]

def summarize():
    rows=[]
    for k in range(3):
        for exp,contrast in [('e1152','L-N'),('e1153','excluded-N')]:
            days,values=series(k,exp)
            gain,pct=intervals(days,values)
            cap=pd.read_csv(HERE.parent/exp/'capacity.csv',dtype={'block':str}).set_index(['block','arm'])
            v=cap.loc[str(k+1),contrast]
            rows.append([k+1,exp,days[0],days[-1],*gain,*pct,v.point,v.lo,v.hi])
    for k,period in enumerate(PERIODS,4):
        days,values,cap=later(period)
        gain,pct=intervals(days,values)
        rows.append([k,'e1151',days[0],days[-1],*gain,*pct,*cap])
    table=pd.DataFrame(rows,columns=['block','source','first','last','R','r_lo','r_hi','R_pct','pct_lo','pct_hi','C','c_lo','c_hi'])
    pairs=[]
    for mode,skip in [('original','e1153'),('early_excluded','e1152')]:
        group=table[table.source!=skip]
        for a,b in itertools.combinations(group.itertuples(),2):
            dr,dc=b.R-a.R,b.C-a.C
            pairs.append([mode,a.block,b.block,dr,dc,int(np.sign(dr)*np.sign(dc))])
    pairs=pd.DataFrame(pairs,columns=['model','first','second','rank_difference','capacity_difference','direction'])
    primary=pairs[pairs.model=='original']
    counts=primary.direction.value_counts()
    verdict={'concordant':int(counts.get(1,0)),'discordant':int(counts.get(-1,0)),'tied':int(counts.get(0,0))}
    verdict['order']='reversed_pairs' if verdict['discordant'] else 'tied' if verdict['tied'] else 'preserved'
    TABLES.mkdir(exist_ok=True,parents=True)
    table.to_csv(TABLES/'periods.csv',index=False)
    pairs.to_csv(TABLES/'pairs.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict)

if __name__=='__main__':
    summarize()
