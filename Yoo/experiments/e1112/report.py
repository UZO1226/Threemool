"""Compare direct supervision with frozen action representations at matched states."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from supervised import ARMS, CONDITIONS, HERE, OUT, ROOT, SOURCE, TARGETS

MODELS=(*ARMS,'original_F')
CONTRASTS={'probe_F_minus_H':('feasibility_probe','head_probe'),
           'probe_F_minus_score':('feasibility_probe','original_F'),
           'tree_minus_score':('tree','original_F'),'net_minus_score':('direct_net','original_F')}


def extract(c):
    stacks=[]
    for seed in range(32):
        with np.load(OUT/f'seed{seed}.npz') as z:
            np.testing.assert_array_equal(z['arms'],ARMS)
            a=z['pred'][:,CONDITIONS.index(c)]
        with np.load(ROOT/f'e1109/seed{seed}/feasibility.npz') as z:
            orig=z[c][:,1:,0]-z[c][:,1:,1]
        stacks.append(np.concatenate([a,np.broadcast_to(orig[None,:,:,None],(1,135,6,2))],axis=0))
    return np.array(stacks).transpose(2,3,0,1,4)


def estimates(x,y,h,ids):
    by_stage=[]
    for j in range(6):
        values=x[ids,j]
        ranks=rankdata(np.column_stack((values.reshape(len(ids),-1),y[ids,j],h[ids,j])),axis=0)
        ranks-=ranks.mean(0)
        hc=ranks[:,-1:]
        v=ranks[:,:-1]-hc*((hc.T@ranks[:,:-1])/(hc.T@hc))
        v/=np.linalg.norm(v,axis=0)
        pred=v[:,:-2].reshape(values.shape)
        by_stage.append((pred*v[:,-2:][:,None,None,:]).sum(0))
    avg=np.mean(by_stage,axis=0)
    assert np.isfinite(avg).all()
    deltas=[avg[:,MODELS.index(a)]-avg[:,MODELS.index(b)] for a,b in CONTRASTS.values()]
    return np.concatenate([avg,np.stack(deltas,axis=1)],axis=1)


def main():
    rng=np.random.default_rng(1112)
    seeds=rng.integers(32,size=(10000,32))
    dates=((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    rows,individual=[],[]
    for c in CONDITIONS:
        with np.load(SOURCE/f'{c}.npz') as z:
            y=np.stack([z[k][:,1:] for k in TARGETS],axis=-1);h=z['state'][:,1:,0]
        x=extract(c)
        point=estimates(x,y,h,np.arange(135))
        days=np.stack([estimates(x,y,h,(5*d[:,None]+np.arange(5)).ravel()).mean(0) for d in dates])
        for i,name in enumerate((*MODELS,*CONTRASTS)):
            for j,target in enumerate(TARGETS):
                v=point[:,i,j];slo,shi=np.quantile(v[seeds].mean(1),[.025,.975])
                dlo,dhi=np.quantile(days[:,i,j],[.025,.975])
                base=dict(condition=c,target=target,method=name)
                rows.append(dict(**base,mean=v.mean(),positive=int((v>0).sum()),seed_lo=slo,seed_hi=shi,
                                 day_lo=dlo,day_hi=dhi))
                individual.extend(dict(**base,seed=n,partial=w) for n,w in enumerate(v))
    s=pd.DataFrame(rows)
    direct=s.query("method in ['tree','direct_net'] and condition!='held' and target=='daily'")
    v={}
    for m,g in direct.groupby('method'):
        assert len(g)==2
        v[m]={f'cells_at_{level}':int(((g['mean']>=level)&(g.day_lo>0)).sum()) for level in [.1,.2]}
    v['all_direct_below_point_010']=bool((direct['mean']<.10).all())
    v['probe_gain_cells']=int((s.query("method=='probe_F_minus_H'").seed_lo>0).sum())
    choice=[]
    for seed in range(32):
        with np.load(OUT/f'seed{seed}.npz') as z:
            for name,value,loss in zip(ARMS,z['choices'],z['validation']):
                choice.append(dict(seed=seed,method=name,choice=value,inner_mse=min(loss)))
    pd.DataFrame(choice).to_csv(HERE/'choices.csv',index=False)
    s.to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(individual).to_csv(HERE/'seeds.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(v,indent=2)+'\n')
    print(v,flush=True)


if __name__=='__main__':
    main()
