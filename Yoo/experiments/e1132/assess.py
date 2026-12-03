"""Score the fixed operating point, common-state ranks and equal-air contrasts."""
from itertools import combinations, product
import importlib.util
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from replay import HERE, OUT, ROOT, REF, DEPTH, prev

spec=importlib.util.spec_from_file_location('e1121_report',HERE.parent/'e1121/report.py')
stat=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stat)
OLD=(0,198,1,2,3,4,5,6)


def metrics(path):
    n=len(path)
    return REF.metrics(path).reshape(n,-1,5,4).mean(2)


def change(v):
    d=v-v[:,:1]
    d[:,:,0]*=-100/v[:,0:1,0]
    return d


def operating():
    rows=[];byfit=[]
    for group,seeds in [('old',OLD[1:]),('new',prev.SEEDS)]:
        for period in ('train','held','dev_raw'):
            panels=[]
            for fit in seeds:
                if group=='new':
                    with np.load(OUT/f'fit_{fit}.npz') as z:
                        days=z[period+'_days']
                        v=metrics(z[period+'_trace'])
                else:
                    path=ROOT/(f'e1129/train_{fit}.npz' if period=='train' else f'e1121/{period}_{fit}.npz')
                    with np.load(path) as z:
                        days=z['day']
                        idx=1 if period=='train' else np.flatnonzero((z['arm']=='N')&(z['q']==25)&z['last']).item()
                        v=metrics(z['trace'][[0,idx]])
                if panels:np.testing.assert_array_equal(prior,days)
                prior=days
                panels.append(v)
                byfit.append([group,period,fit,*change(v.mean(1)[None])[0,1]])
            data=change(np.einsum('bd,rdk->brk',stat.weights(days),np.mean(panels,0)))[:,1,:]
            for key,col in zip(stat.METRICS,data.T):
                rows.append([group,period,key,*stat.summary(col)])
    summary=pd.DataFrame(rows,columns=['group','period','metric','point','lo','hi','valid'])
    summary.to_csv(HERE/'operating.csv',index=False)
    pd.DataFrame(byfit,columns=['group','period','fit',*stat.METRICS]).to_csv(HERE/'by_fit.csv',index=False)
    pt=summary.pivot(index='period',columns=['group','metric'],values='point')
    return {p:bool(abs(row['new','air_pct']-row['old','air_pct'])>.3 or
                   abs(row['new','nh']-row['old','nh'])>.015) for p,row in pt.iterrows()}


def depth():
    daily=[]
    for fit in prev.SEEDS:
        with np.load(OUT/f'fit_{fit}.npz') as z,np.load(ROOT/f'e1131/dev_{fit}.npz') as nz:
            days=z['dev_raw_days']
            np.testing.assert_array_equal(days,nz['day'])
            parts=[metrics(z['dev_raw_trace'][:1]),metrics(z['u']),metrics(nz['trace'][nz['arm']=='N'])]
            daily.append(np.concatenate(parts))
    d=change(np.einsum('bd,rdk->brk',stat.weights(days),np.mean(daily,0)))
    rows=[];diff=[];passes=[]
    for b in (1.,1.5):
        vals={}
        for arm,sl in [('U',slice(1,1+len(DEPTH))),('N',slice(1+len(DEPTH),None))]:
            vals[arm]=stat.crossing(d[:,sl],b)
            for key,col in zip(stat.METRICS,vals[arm].T):
                rows.append([b,arm,key,*stat.summary(col)])
        point,lo,hi,count=stat.summary(vals['U'][:,1]-vals['N'][:,1])
        diff.append([b,point,lo,hi,count])
        passes.append(lo>0 and count==399)
    pd.DataFrame(rows,columns=['budget','arm','metric','point','lo','hi','valid']).to_csv(HERE/'matched.csv',index=False)
    pd.DataFrame(diff,columns=['budget','point','lo','hi','valid']).to_csv(HERE/'concentration.csv',index=False)
    return bool(all(passes))


def calendar_samples(days):
    offsets=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
    size=offsets[-1]+1
    index={x:i for i,x in enumerate(offsets)}
    rng=np.random.default_rng(1121)
    for _ in range(399):
        block=(rng.integers(size,size=(size+3)//4)[:,None]+np.arange(4)).ravel()[:size]%size
        yield np.array([index[x] for x in block if x in index])


def corr(y,nh):
    # Shape is episode x stage x fit. Rank residualization is repeated within each resample.
    r=rankdata(y,axis=0);r-=r.mean(0)
    x=rankdata(nh,axis=0);x-=x.mean(0)
    r-=x[:,:,None]*((r*x[:,:,None]).sum(0)/(x*x).sum(0)[:,None])
    r/=np.linalg.norm(r,axis=0)
    return np.einsum('dsf,dsg->fg',r,r)/r.shape[1]


def rank_agreement():
    with np.load(REF.SOURCE/'dev_raw.npz') as z:
        days=z['day'];nh=z['state'][:,1:,0]
    raw=[];local=[]
    for fit in (*OLD,*prev.SEEDS):
        path=ROOT/f'e1113/dev_raw_{fit}.npz' if fit in OLD else OUT/f'fit_{fit}.npz'
        with np.load(path) as z:
            trace=z['trace' if fit in OLD else 'effect'][:,1:,:]
            raw.append(5*trace.mean(-1))
            local.append(np.stack([trace[:,j,(j+1)*12:(j+2)*12].mean(-1) for j in range(6)],axis=1))
    targets=[np.stack(y,-1) for y in [raw,local]]
    pairs=[list(combinations(range(8),2)),list(combinations(range(8,16),2)),list(product(range(8),range(8,16)))]
    def evaluate(ids):
        ep=(ids[:,None]*5+np.arange(5)).ravel()
        tables=[]
        for y in targets:
            c=corr(y[ep],nh[ep])
            tables.append([c[tuple(np.array(ix).T)].mean() for ix in pairs])
        return np.array(tables)
    point=evaluate(np.arange(27))
    # Legacy e1113 used consecutive available-day blocks; confirm its reported interval separately.
    rng=np.random.default_rng(1113)
    legacy=((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    old=pd.read_csv(HERE.parent/'e1113/agreement.csv').query("condition=='dev_raw' and scale=='member' and group=='pair' and stage=='1:6'").set_index('target')
    # Limit the legacy replay to the original eight fits.
    for j,name in enumerate(['daily','local']):
        vs=[]
        for sample in legacy:
            ids=(sample[:,None]*5+np.arange(5)).ravel()
            c=corr(targets[j][ids,:,:8],nh[ids])
            vs.append(c[np.triu_indices(8,1)].mean())
        np.testing.assert_allclose([point[j,0],*np.quantile(vs,[.025,.975])],
                                   old.loc[name,['point','day_lo','day_hi']].to_numpy(float),atol=1e-9)
    allvals=np.stack([point,*[evaluate(d) for d in calendar_samples(days)]])
    rows=[]
    for j,name in enumerate(['old','new','cross']):
        daily=allvals[:,0,j];short=allvals[:,1,j]
        for label,x in [('daily',daily),('local',short),('local_minus_daily',short-daily)]:
            rows.append([name,label,*stat.summary(x)])
    for k,label in enumerate(['daily','local']):
        rows.append(['new_minus_cross',label,*stat.summary(allvals[:,k,1]-allvals[:,k,2])])
    pd.DataFrame(rows,columns=['group','target','point','lo','hi','valid']).to_csv(HERE/'agreement.csv',index=False)
    return dict(low_and_local_higher=bool(point[0,1]<.3 and point[1,1]-point[0,1]>=.1),
                high=bool(point[0,1]>=.5),cross_lower_daily=bool(point[0,1]-point[0,2]>.1))


if __name__=='__main__':
    result=dict(operating_moved=operating(), concentrated_repeated=depth(), agreement=rank_agreement())
    (HERE/'verdict.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
