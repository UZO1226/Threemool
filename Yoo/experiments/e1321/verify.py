"""Verify nitrogen predictions with direct estimator calls and independent aggregation."""
import numpy as np
import pandas as pd
from pathway import out,root,names,models,Dynamics
data=np.load(root/'e1287/inputs.npz')
obs,zone,exo,days,blocks=[data[k] for k in ('state','zone','exo','days','blocks')]
cases=pd.read_csv(out/'cases.csv')
summary=pd.read_csv(out/'effects.csv').set_index(['source','metric'])
daily=pd.read_csv(out/'daily.csv')
selection=np.load(root/'e1320/selection.npz')['chosen']
assert (len(cases),len(summary),len(daily))==(2088,14,90)
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
for si,source in enumerate(names):
    src=np.load(root/f'e1319/{source}.npz')
    flow=src['flows']
    allterms=[]
    for evaluator in names:
        arc=np.load(out/f'{source}_{evaluator}.npz')
        np.testing.assert_array_equal(arc['days'],days)
        np.testing.assert_array_equal(arc['blocks'],blocks)
        np.testing.assert_array_equal(arc['cells'],['00','10','01','11'])
        d,m,lag=[arc[k] for k in ('day','member','lag')]
        expected=[(i,j,k) for i,j in np.argwhere(src['opening']>=0) for k in range(4,13)]
        np.testing.assert_array_equal(np.column_stack([d,m,lag]),expected)
        paths=arc['nitrogen']
        baseline=np.load(root/f'e1320/{evaluator}.npz')['states'][si]
        dyn=Dynamics(models[evaluator])
        fact=np.load(root/f'e1287/{evaluator}.npz')['factual']
        i,t=np.indices((len(d),95)).reshape(2,-1)
        dd,mm=d[i],m[i]
        previous=(t-1).clip(0)
        for c,(use_command,use_do) in enumerate(((False,False),(True,False),(False,True),(True,True))):
            act=lag[i]-2 if use_command else np.zeros_like(i)
            oxygen=lag[i]-2 if use_do else np.zeros_like(i)
            n=np.where((t>0)[:,None],paths[c,i,previous],obs[dd,0,:2])
            o=np.where((t>0)[:,None],baseline[oxygen,dd,mm,previous,2:],obs[dd,0,2:])
            prev=np.where((t>0)[:,None],flow[act,dd,mm,previous],zone[dd,0])
            x=np.column_stack([n,o,exo[dd,t],flow[act,dd,mm,t]/1000,prev/1000])
            prediction=np.empty_like(n)
            for member in np.unique(mm):
                use=mm==member
                for j in range(2):
                    prediction[use,j]=dyn.models[int(member)][j].predict(x[use])
            clipped=np.clip(n+prediction,0,dyn.hi[:2])
            np.testing.assert_allclose(paths[c,i,t],np.maximum(0,obs[dd,t+1,:2]+(clipped-fact[dd,mm,t,:2])),rtol=0,atol=1e-10)
        y=(paths[...,0]>4).sum(-1)*15
        y0,y1,y2,y3=y
        interaction=y3+y0-y1-y2
        a=y1-y0+interaction/2
        b=y2-y0+interaction/2
        terms=np.column_stack([y3-y0,a,b,interaction])
        np.testing.assert_array_equal(terms[:,0],a+b)
        rows=cases[(cases.source==source)&(cases.evaluator==evaluator)]
        np.testing.assert_array_equal(rows.date,days[d])
        np.testing.assert_array_equal(rows[['member','lag','selected']].values,np.column_stack([m,lag,selection[si,d,m]==lag-2]))
        np.testing.assert_array_equal(rows.iloc[:,6:].values,np.column_stack([y.T,terms]))
        allterms.append(terms)
        print(source,evaluator,paths.shape[:3],'all nitrogen updates and candidate rows match',flush=True)
    total,a,b,inter=(allterms[1]-allterms[0]).T
    table=np.column_stack([total,a,b,abs(total),abs(a),abs(b),abs(b)-abs(a)])
    for metric,j in zip(daily.columns[2:],range(7)):
        v=np.array([table[d==k,j].sum()/45 for k in range(45)])
        row=summary.loc[source,metric]
        np.testing.assert_allclose(daily[daily.source==source][metric].values,v,atol=1e-10)
        np.testing.assert_allclose(row.values,[v.mean(),*np.percentile(v[draw].mean(1),[2.5,97.5]),len(d),(a*b<0).sum(),(inter!=0).sum()],atol=1e-10)
