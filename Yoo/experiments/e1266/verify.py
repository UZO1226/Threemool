"""Rebuild daily results and paired intervals from the episode arrays."""
from pathlib import Path
import csv
import os
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1266_OUT', root/'e1266'))
def rows(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

effects, days_table, gates = [rows(f) for f in ('effects.csv','daily.csv','team.csv')]
assert (len(effects),len(days_table),len(gates)) == (144,2880,16)
with np.load(root/'e1260/locked.npz') as z:
    days=z['days'][23:]
    blocks=z['blocks'][23:]
rng=np.random.default_rng(0)
draws=np.column_stack([rng.choice(np.where(blocks==g)[0],(3000,int((blocks==g).sum()))) for g in range(1,5)])
weights=np.vstack((np.ones(90)/90, [np.bincount(row,minlength=90)/90 for row in draws],
                   (1-np.eye(90))/89))
def measures(t):
    p=t.reshape(90,5,95,-1)
    return np.column_stack((p[:,:,:,0].sum((1,2))/20,3*(p[:,:,:,1]>4).sum((1,2)),
                            3*(p[:,:,:,2]>2).sum((1,2))))
def diff(m,a):
    return np.stack((100*(m[:,0]-a[:,0])/a[:,0],m[:,1]-a[:,1],m[:,2]-a[:,2]),axis=1)
for w in ('v11','past148'):
    arrays={}
    def trace(e,name):
        with np.load(root/e/f'{w}_{name}.npz') as z:
            return z['trace']
    linked=trace('e1264','M')
    arrays['linked']=(measures(trace('e1258','A')[115:]),measures(linked))
    arrays['full5']=(measures(trace('e1265','full5')),measures(trace('e1265','full5_M')))
    pieces=[]
    for j in range(5):
        a=trace('e1265',f'omit{j}')
        with np.load(out/f'{w}_omit{j}_M.npz') as z:
            m=z['trace']
            np.testing.assert_array_equal(z['day'],days)
            np.testing.assert_array_equal(z['plant'],np.tile(np.arange(5),90))
            assert z['excluded']==j
        np.testing.assert_array_equal(m[:,:24],a[:,:24])
        np.testing.assert_array_equal(m[j::5,:,:3],linked[j::5,:,:3])
        pair=(measures(a),measures(m))
        pieces.append(pair)
        arrays[f'omit{j}']=pair
    arrays['blind4']=sum(np.array(x)/5 for x in pieces)
    summary={k:[weights@a,weights@m] for k,(a,m) in arrays.items()}
    full=diff(summary['full5'][1],summary['full5'][0])
    for name,(a,m) in summary.items():
        sel=lambda row: row['committee']==name and row['world']==w
        for label, daily in zip(('A','M'),arrays[name]):
            table=[row for row in days_table if sel(row) and row['target']==label]
            assert [row['date'] for row in table]==list(days.astype(str))
            actual=[[float(row[k]) for k in ('air_m3','nh4_min','do_min')] for row in table]
            np.testing.assert_allclose(actual,daily)
        target=diff(m,a)
        team=diff(m,summary['linked'][0])
        gate,=[z for z in gates if sel(z)]
        assert bool(int(gate['team_pass'])) == bool(team[0,0]<=-1 and max(team[0,1:])<=0)
        for row in filter(sel,effects):
            k=('air_pct','nh4_min','do_min').index(row['metric'])
            values={'M_minus_A':target,'M_minus_linked_A':team,
                    'full_minus_committee_target_effect':full-target}[row['contrast']][:,k]
            lo,hi=np.percentile(values[1:3001],[2.5,97.5])
            expected=[values[0],lo,hi,values[3001:].min(),values[3001:].max()]
            np.testing.assert_allclose([float(row[c]) for c in ('delta','low','high','loo_min','loo_max')],
                                       expected,atol=1e-8)
    print(w,'prefix, diagonal, all daily values, contrasts, intervals, deletion bounds and gates verified')
