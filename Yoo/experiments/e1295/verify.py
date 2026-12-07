"""Independent candidate census and graph-matching upper bound certificates."""
from itertools import combinations
import os
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1295_OUT',root/'e1295'))
with np.load(root/'e1287/inputs.npz') as z:
    order = np.argsort(z['days'])
    date,state,air = (z[k][order] for k in ('days','state','zone'))
raw = []
for i,j in combinations(range(45),2):
    if np.datetime64(date[j])-np.datetime64(date[i])>np.timedelta64(7,'D'): continue
    for t in range(4,92):
        delta = [air[a,t].sum()/air[a,t-1].sum() for a in (i,j)]
        c,s = (i,j) if delta[0]<delta[1] else (j,i)
        lo,hi = sorted(delta)
        if not (.90-1e-12<=lo<=.98+1e-12 and .99-1e-12<=hi<=1.01+1e-12): continue
        prior = [sum(air[a,h].sum() for h in range(t-4,t)) for a in (i,j)]
        if max(prior)>1.1*min(prior): continue
        if abs(state[i,t,0]-state[j,t,0])>.5 or abs(max(state[i,t,2:])-max(state[j,t,2:]))>.25: continue
        def minutes(d,nh):
            return 15*sum((v[0]>4 if nh else max(v[2:])>2) for v in state[d,t+1:t+5])
        raw.append([i,j,t,c,s,minutes(c,True),minutes(s,True),minutes(c,False),minutes(s,False),date[c],date[s]])
frame = pd.read_csv(out/'candidates.csv')
pd.testing.assert_frame_equal(frame,pd.DataFrame(raw,columns=frame.columns))
keys = ['cut_day','stable_day','slot']
old = pd.read_csv(root/'e1294/windows.csv')
assert len(frame.merge(old,on=keys))==20
table = pd.read_csv(out/'bounds.csv').set_index('objective')
witness = pd.read_csv(out/'witnesses.csv')
graphs = {name:nx.Graph() for name in ('windows','pairs','nh_pairs','do_pairs')}
for (i,j),group in frame.groupby(['i','j']):
    last,n = -4,0
    for t in sorted(group.slot):
        if t>=last+4: last,n=t,n+1
    for graph,weight in [('windows',n),('pairs',1),('nh_pairs',int((group.cut_nh!=group.stable_nh).any())),
                         ('do_pairs',int((group.cut_do!=group.stable_do).any()))]:
        if weight: graphs[graph].add_edge(i,j,weight=weight)
upper = {}
for target,g in graphs.items():
    matching = nx.max_weight_matching(g)
    upper[target] = sum(g.edges[i,j]['weight'] for i,j in matching)
    assert upper[target]==table.loc[target,'maximum']
for target,indices in witness.groupby('objective'):
    subset = frame.loc[indices.candidate]
    pairs = subset[['i','j']].drop_duplicates().values.ravel()
    assert len(pairs)==len(set(pairs))
    assert all(np.all(np.diff(sorted(p.slot))>=4) for _,p in subset.groupby(['i','j']))
    counts = [len(subset),len(pairs)//2]+[len(subset.loc[subset['cut_'+m]!=subset['stable_'+m],['i','j']].drop_duplicates()) for m in ('nh','do')]
    if target=='joint': assert np.all(np.array(counts)>=[30,10,5,5])
    else: assert upper[target]==counts[list(graphs).index(target)]
assert not table.loc['joint','feasible'] and (upper['nh_pairs']<5 or upper['do_pairs']<5)
print('Exact agreement for all candidates, all 20 previous windows, MILP witnesses and four independent graph bounds:',upper)
for m in ('nh','do'):
    print(m,'either arm positive',((frame['cut_'+m]+frame['stable_'+m])>0).sum(),
          'unequal windows',(frame['cut_'+m]!=frame['stable_'+m]).sum())
