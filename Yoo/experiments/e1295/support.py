"""Count the largest feasible recorded-cut comparisons under date and window exclusivity."""
from itertools import combinations,product
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1295_OUT',ROOT/'e1295'))
METRICS = ('windows','pairs','nh_pairs','do_pairs')
MINIMUM = np.array([30,10,5,5])


def candidates(days,flow,levels):
    result = []
    t = np.arange(4,92)
    previous = np.mean([flow[:,t-j] for j in (1,2,3,4)],axis=0)
    change = 100*(flow[:,t]/flow[:,t-1]-1)
    cut = (change>=-10-1e-10)&(change<=-2+1e-10)
    stable = abs(change)<=1+1e-10
    for i,j in combinations(range(len(days)),2):
        if (days[j]-days[i])/np.timedelta64(1,'D')>7: continue
        eligible = ((cut[i]&stable[j])|(cut[j]&stable[i]))
        eligible &= np.maximum(previous[i],previous[j])<=1.10*np.minimum(previous[i],previous[j])
        eligible &= np.all(abs(levels[i,t]-levels[j,t])<=[.5,.25],axis=1)
        for k in np.flatnonzero(eligible):
            c,s = (i,j) if cut[i,k] else (j,i)
            result.append((i,j,int(t[k]),c,s))
    frame = pd.DataFrame(result,columns='i j slot cut stable'.split())
    for idx,name in enumerate(('nh','do')):
        for side in ('cut','stable'):
            future = levels[frame[side].to_numpy()[:,None],frame.slot.to_numpy()[:,None]+np.arange(1,5),idx]
            frame[f'{side}_{name}'] = 15*(future>(4,2)[idx]).sum(1)
    return frame


def totals(chosen):
    groups = chosen.groupby(['i','j'])
    return np.array([len(chosen),groups.ngroups,
                     *[chosen[chosen['cut_'+m]!=chosen['stable_'+m]][['i','j']].drop_duplicates().shape[0] for m in ('nh','do')]])


def optimize(frame,minimum):
    groups = list(frame.groupby(['i','j']).groups.items())
    n,g = len(frame),len(groups)
    width = n+3*g
    rows,cols,values,lower,upper = [],[],[],[],[]
    def add(terms,lo=-np.inf,hi=np.inf):
        for col,value in terms:
            rows.append(len(lower)); cols.append(col); values.append(value)
        lower.append(lo); upper.append(hi)
    by_day = {}
    for k,((i,j),ids) in enumerate(groups):
        edge = n+k
        for day in (i,j): by_day.setdefault(day,[]).append(edge)
        add([(edge,1)]+[(a,-1) for a in ids],hi=0)
        slots = frame.slot.loc[ids]
        for t in slots:
            overlap = slots[(slots>=t)&(slots<t+4)].index
            add([(a,1) for a in overlap]+[(edge,-1)],hi=0)
        for h,name in enumerate(('nh','do'),1):
            informative = frame.loc[ids,'cut_'+name]!=frame.loc[ids,'stable_'+name]
            add([(edge+h*g,1)]+[(a,-1) for a in informative[informative].index],hi=0)
    for edges in by_day.values():
        add([(a,1) for a in edges],hi=1)
    matrix = coo_matrix((values,(rows,cols)),shape=(len(lower),width)).tocsc()
    constraints = [LinearConstraint(matrix,lower,upper)]
    vectors = np.zeros((4,width))
    vectors[0,:n] = 1
    for k in range(3): vectors[k+1,n+k*g:n+(k+1)*g] = 1
    report,witness = [],[]
    for k,name in enumerate((*METRICS,'joint')):
        joint = name=='joint'
        conditions = constraints + ([LinearConstraint(vectors,minimum,np.inf)] if joint else [])
        objective = np.zeros(width) if joint else -vectors[k]
        res = milp(objective,integrality=np.ones(width),bounds=Bounds(0,1),
                   constraints=conditions,options={'mip_rel_gap':0.})
        assert res.status in ((0,2) if joint else (0,)),(name,res.message)
        ok = res.status==0
        optimum = np.nan
        if ok:
            assert np.max(abs(res.x-np.rint(res.x)))<1e-6
            selected = frame.loc[res.x[:n]>.5]
            counts = totals(selected)
            if joint: assert np.all(counts>=minimum)
            else:
                optimum = counts[k]
                np.testing.assert_allclose([res.fun,res.mip_dual_bound],-optimum,atol=1e-6)
            witness += [(name,a) for a in selected.index]
        report.append((name,res.status,ok,optimum,res.message))
    return pd.DataFrame(report,columns='objective status feasible maximum solver_message'.split()),pd.DataFrame(witness,columns=['objective','candidate'])


def smoke():
    frame = pd.DataFrame([(0,1,4,15,0,0,0),(0,1,5,0,0,0,15),(0,1,8,0,0,0,0),
                          (1,2,4,0,0,15,0),(2,3,4,0,0,15,0)],
                         columns='i j slot cut_nh stable_nh cut_do stable_do'.split())
    possibilities = []
    for mask in product((False,True),repeat=len(frame)):
        pick = frame[list(mask)]
        pairs = pick[['i','j']].drop_duplicates().values.ravel()
        if len(set(pairs))!=len(pairs): continue
        if any(np.any(np.diff(v.slot.sort_values())<4) for _,v in pick.groupby(['i','j'])): continue
        possibilities.append(totals(pick))
    for limits in ([3,2,1,1],[3,2,2,2]):
        table,_ = optimize(frame,limits)
        np.testing.assert_array_equal(table.maximum[:4],np.max(possibilities,axis=0))
        assert table.feasible.iloc[-1] == np.any(np.all(np.array(possibilities)>=limits,axis=1))


def run():
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order = np.argsort(z['days'])
        days = z['days'][order].astype('datetime64[D]')
        w = z['state'][order]
        f = z['zone'][order].sum(-1)
    frame = candidates(days,f,np.stack((w[...,0],w[...,2:].max(-1)),axis=-1))
    frame['cut_day'],frame['stable_day'] = days[frame.cut],days[frame.stable]
    old = pd.read_csv(ROOT/'e1294/windows.csv')
    key = ['cut_day','stable_day','slot']
    assert len(old)==20 and set(map(tuple,old[key].values)).issubset(set(map(tuple,frame.astype({'cut_day':'str','stable_day':'str'})[key].values)))
    result,witness = optimize(frame,MINIMUM)
    OUT.mkdir(exist_ok=True)
    for name,table in [('candidates',frame),('bounds',result),('witnesses',witness)]:
        table.to_csv(OUT/(name+'.csv'),mode='x',index=False)
    print('eligible windows, date pairs, informative NH4/DO date pairs before exclusivity',totals(frame))
    print(result.to_string(index=False))


if __name__=='__main__':
    smoke()
    if sys.argv[1:]!=['smoke']: run()
