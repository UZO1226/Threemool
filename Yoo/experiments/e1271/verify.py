"""Reconstruct the prescribed windows from archived physical flow and check all reported contrasts."""
import csv
import numpy as np
from report import root,out,keys

def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))
daily,effects,evt=map(read,['daily.csv','effects.csv','events.csv'])
assert [len(daily),len(effects)]==[1620,84]
with np.load(root/'e1260/locked.npz') as z:
    blocks=z['blocks'][23:]
rng=np.random.default_rng(0)
weights=np.zeros((3000,90),int)
for b in np.unique(blocks):
    g=np.flatnonzero(blocks==b)
    for j,draw in enumerate(rng.choice(g,(3000,len(g)))):
        weights[j]+=np.bincount(draw,minlength=90)
for world in ('v11','past148'):
    with np.load(root/'e1268'/f'{world}.npz') as z:
        base=z['trace'][0]
        ev=z['event']
    with np.load(out/f'{world}.npz') as z:
        days,ids,ends,arms,traces,amount=[z[k] for k in ('day','ids','event','arms','trace','amount')]
    np.testing.assert_array_equal(ids,np.flatnonzero(ev>=0))
    np.testing.assert_array_equal(ends,ev[ids])
    np.testing.assert_array_equal(traces[0],base[ids])
    rows={(r['arm'],r['day'],int(r['member'])):r for r in evt if r['world']==world}
    val={}
    for j,name in enumerate(arms):
        tr=traces[j]
        for i,(ep,e) in enumerate(zip(ids,ends)):
            a=base[ep,:,0]
            expected=a.copy()
            inc=[]
            for k in (0,1):
                early,late,repay=e-3+k,e-1+k,e+1+k
                dose=min(9000-a[early],9000-a[late],a[repay])
                assert dose==amount[i,k]
                dest=early if name.endswith('early') else late
                if name.startswith('max'):
                    expected[dest]=9000
                elif name!='baseline':
                    expected[dest]+=dose
                    if name.startswith(('move','feedback')):
                        expected[repay]-=dose
                inc.append(dose)
            stop=e+3 if name.startswith('feedback') else 95
            np.testing.assert_allclose(tr[i,:stop,0],expected[:stop],atol=1e-9,rtol=0)
            if name.startswith('feedback'):
                counterpart=np.flatnonzero(arms==name.replace('feedback','move')).item()
                np.testing.assert_array_equal(tr[i,:stop],traces[counterpart,i,:stop])
            r=rows[name,days[ep//5],ep%5]
            assert int(r['prevented'])==(tr[i,e,1]<=4)
            assert int(r['clear_to_end'])==(tr[i,e:,1]<=4).all()
            np.testing.assert_allclose([float(r['available_m3']),float(r['added_m3'])],
                [sum(inc)/4,sum(tr[i,t,0]-a[t] for t in range(e-3,e+1))/4])
        allpaths=base.copy()
        allpaths[ids]=tr
        for k,metric in enumerate(keys):
            x=allpaths[:,:,k].reshape(90,5,95)
            v=x.sum((1,2))/20 if k==0 else 3*(x>(4 if k==1 else 2)).sum((1,2))
            val[name,metric]=v
            records=[r for r in daily if (r['world'],r['arm'])==(world,name)]
            np.testing.assert_array_equal(days,[r['day'] for r in records])
            np.testing.assert_allclose(v,[float(r[metric]) for r in records])
    for r in [r for r in effects if r['world']==world]:
        d=val[r['arm'],r['metric']]-val[r['ref'],r['metric']]
        np.testing.assert_allclose([d.mean(),*np.percentile(weights@d/90,[2.5,97.5])],
            [float(r[k]) for k in ('delta','low','high')],atol=1e-8)
    print(world,'schedule, support, continuity, date and interval checks passed')
