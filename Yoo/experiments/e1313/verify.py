"""Check replay using complete scalar cohorts, independent of the online counters."""
import numpy as np
import pandas as pd
from budget import out,root,models,Dynamics

def cohort_pick(label,values):
    if label!='F' and len(values)>=3:
        for j in range(2,min(4,len(values))):
            if values[j]>max(values[:2]):
                return j
    return 4 if len(values)==5 else None

assert cohort_pick('G',[2,2,2,2,2])==4
assert cohort_pick('S',[2,3,4])==2
assert cohort_pick('F',[2,3,4]) is None

data=np.load(root/'e1287/inputs.npz')
logged,raw,exo,days,blocks=[data[k] for k in ('state','zone','exo','days','blocks')]
first=np.broadcast_to(logged[:,None,:1],(len(days),5,1,5))
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day'])
usage=pd.read_csv(out/'usage.csv').set_index(['model','arm','day','code'])
shadow=pd.read_csv(out/'shadow.csv').set_index(['model','arm','group','day'])
effects=pd.read_csv(out/'effects.csv')
assert [len(v) for v in (daily,usage,shadow,effects)]==[540,1080,540,34]
gen=np.random.default_rng(0)
draw=np.column_stack([gen.choice(g,(3000,len(g))) for b in sorted(set(blocks)) for g in [np.flatnonzero(blocks==b)]])
for name in models:
    z=np.load(out/f'{name}.npz')
    np.testing.assert_array_equal(z['days'],days)
    np.testing.assert_array_equal(z['blocks'],blocks)
    base=np.load(root/f'e1302/{name}.npz')
    flows=[*base['flows'][2:4]]
    for k in range(2,5):
        rest=raw[:,:95].copy()
        rest[...,k]=0
        total=rest.sum(-1)
        shift=.018*np.minimum(raw[:,:95,k],total)
        offset=rest*np.divide(shift,total,out=np.zeros_like(shift),where=total>0)[...,None]
        offset[...,k]=-shift
        flows.append(.982*raw[:,:95]+offset)
    flows=np.stack(flows)
    factual=np.load(root/f'e1287/{name}.npz')['factual']
    ev=Dynamics(models[name]); planner=Dynamics(models['mapped'])
    archive=np.load(root/f'e1310/{name}.npz')
    x=archive['states'][3]; sug=archive['choices'][3]; sc=archive['scores'][3,...,1]
    high=(np.concatenate([x[None],np.load(root/f'e1308/{name}.npz')['shadow']])[...,2:]>2).any(-1)
    level=np.concatenate([first,x[:,:,:-1]],axis=2)[...,2:].max(-1)
    mg=sc[...,0]-np.take_along_axis(sc,sug[...,None],-1)[...,0]
    metrics={}; net={}
    paths=z['states']; proposals=z['proposal']; choices=z['choice']; gains=z['gain']
    for a,label in enumerate('GSFLUH'):
        path=paths[a] if a<3 else base['states'][a-3]
        v=15*np.stack([(path[...,0]>4).sum(-1),(path[...,2:].max(-1)>2).sum(-1)],-1).mean(1)
        metrics[label]=v
        rows=daily.loc[(name,label)].loc[days]
        np.testing.assert_allclose(rows[['nh4','max_do']],v,atol=1e-10)
        np.testing.assert_allclose(rows.air,raw[:,:95].sum((1,2))*.25*(1 if label=='L' else .982))
        if a>=3:continue
        p,c,gain=proposals[a],choices[a],gains[a]
        pre=np.concatenate([first,path[:,:,:-1]],axis=2)
        np.testing.assert_array_equal(np.isfinite(gain),pre[...,0]<=4)
        assert (p[pre[...,0]>4]==0).all()
        score=gain if label=='G' else pre[...,2:].max(-1)
        shadow_score=mg if label=='G' else level
        want=np.zeros_like(c); net[label]=[]
        for d,date in enumerate(days):
            totals=np.zeros((2,4),int)
            for k in range(1,5):
                n=full=tail=0
                for m in range(5):
                    ix=np.flatnonzero(p[d,m]==k)
                    n+=len(ix);full+=len(ix)//5
                    for j in range(0,len(ix),5):
                        group=ix[j:j+5]
                        pos=cohort_pick(label,score[d,m,group])
                        if pos is not None:
                            want[d,m,group[pos]]=k
                            tail+=int(len(group)<5)
                    ix=np.flatnonzero(sug[d,m]==k)
                    for j in range(0,len(ix),5):
                        group=ix[j:j+5]
                        row=totals[int(len(group)<5)]
                        row[0]+=len(group)
                        pos=cohort_pick(label,shadow_score[d,m,group])
                        if pos is not None:
                            t=group[pos];row[1]+=1
                            h0,h1=high[[0,k],d,m,t]
                            row[2]+=int(h0 and not h1)
                            row[3]+=int(h1 and not h0)
                np.testing.assert_array_equal(usage.loc[name,label,date,k],[blocks[d],n,full,tail,full+tail])
            for i,group in enumerate(('full','tail')):
                np.testing.assert_array_equal(shadow.loc[name,label,group,date],totals[i])
            net[label].append((totals[0,2]-totals[0,3])/5)
        np.testing.assert_array_equal(c,want)
        d,m,t=np.indices(c.shape).reshape(3,-1)
        cur=pre.reshape(-1,5)
        air=flows[c.flatten(),d,t]
        prev=np.where((t>0)[:,None],flows[c[d,m,np.maximum(t-1,0)],d,np.maximum(t-1,0)],raw[d,0])
        np.testing.assert_allclose(air.sum(-1),.982*raw[d,t].sum(-1),rtol=1e-12)
        assert ((air>=.964*raw[d,t]-1e-9)&(air<=raw[d,t]+1e-9)).all()
        pred=ev.step(cur,exo[d,t],air,prev,m)
        np.testing.assert_allclose(path.reshape(-1,5),np.maximum(0,logged[d,t+1]+(pred-factual[d,m,t])),atol=1e-10,rtol=0)
        ix=np.random.default_rng(313+a).choice(np.flatnonzero(cur[:,0]<=4),60,replace=False)
        vals=[]
        for k in range(5):
            v=np.stack([planner.step(cur[ix],exo[d[ix],t[ix]],flows[k,d[ix],t[ix]],prev[ix],np.full(len(ix),j)) for j in range(5)],axis=1)
            kept=v[np.arange(5)[None,:]!=m[ix,None]].reshape(len(ix),4,5)
            vals.append(np.c_[kept[...,0].mean(1),kept[...,2:].max(-1).mean(1)])
        vals=np.stack(vals,axis=1)
        best=np.where(vals[...,0]<=vals[:,:1,0],vals[...,1],np.inf).argmin(1)
        np.testing.assert_array_equal(best,p.flatten()[ix])
        np.testing.assert_allclose(vals[:,0,1]-vals[np.arange(len(ix)),best,1],gain.flatten()[ix],rtol=0,atol=1e-12)
    for row in effects[effects.model==name].itertuples():
        if row.metric=='shadow_net_full':
            delta=np.array(net['G'])-net['S']
        else:
            delta=(metrics[row.arm]-metrics[row.base])[:,int(row.metric=='max_do')]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],[delta.mean(),*np.percentile(delta[draw].mean(1),[2.5,97.5])],atol=1e-10)
    print(name,'64,125 transitions, 180 proposals including member exclusion, all cohort picks, daily, shadow, quota and interval rows verified')
