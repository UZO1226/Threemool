"""Independent path-by-path checks for trigger timing, pairing and reported summaries."""
import csv
import numpy as np
from report import root,out

def read(name):
    with (out/name).open() as stream:
        return list(csv.DictReader(stream))

daily,effects,alarms = map(read,['daily.csv','effects.csv','alarms.csv'])
assert [len(q) for q in (daily,effects,alarms)]==[900,30,8]
with np.load(root/'e1260/locked.npz') as z:
    blocks = z['blocks'][23:]
rng = np.random.default_rng(0)
weights = sum(np.stack([np.bincount(row,minlength=90) for row in
                        rng.choice(np.where(blocks==b)[0],(3000,(blocks==b).sum()))]) for b in np.unique(blocks))
for w in ('v11','past148'):
    with np.load(root/'e1268'/f'{w}.npz') as z:
        base,opened = z['trace'][[0,2]]
        initial,events,days = z['initial'],z['event'],z['day']
    with np.load(out/f'{w}_trend.npz') as z:
        trend = z['start']
    values = {}
    for arm in ('reference','trend','shift','oracle','open_oracle'):
        if arm=='open_oracle':
            trace=opened
        else:
            with np.load(out/f'{w}_{arm}.npz') as z:
                starts,trace=z['start'],z['trace']
            expected=np.full(len(trace),-1)
            hits=covered=exact=below=0
            for i,start in enumerate(starts):
                nh=np.r_[initial[i],base[i,:,1]]
                if arm=='trend':
                    for t in range(12,88):
                        now,prev=map(float,np.float32(nh[[t,t-1]]))
                        if now<=4 and now+4*(now-prev)>4:
                            expected[i]=t
                            break
                elif arm=='shift':
                    pool=np.flatnonzero(blocks==blocks[i//5])
                    j=pool[list(pool).index(i//5)-1]
                    expected[i]=trend[5*j+i%5]
                elif arm=='oracle' and events[i]>=0:
                    expected[i]=events[i]-3
                cutoff = 95 if start<0 else start
                np.testing.assert_array_equal(trace[i,:cutoff],base[i,:cutoff])
                if start>=0:
                    assert (trace[i,start:start+4,0]==9000).all()
                    hits+=any(nh[t]<=4<nh[t+1] for t in range(start,start+4))
                if events[i]>=0:
                    covered+=int(0<=start<=events[i]<start+4)
                    exact+=int(start==events[i]-3)
                    below+=int(trace[i,events[i],1]<=4)
            np.testing.assert_array_equal(expected,starts)
            row,=[r for r in alarms if (r['world'],r['arm'])==(w,arm)]
            np.testing.assert_array_equal([hits,covered,exact,below,(starts>=0).sum()-hits],
                [int(row[k]) for k in ('hits','caught','exact','below_at_original','false_alarms')])
        tr=trace.reshape(90,5,95,3)
        val=np.column_stack((tr[:,:,:,0].sum((1,2))/20,3*(tr[:,:,:,1]>4).sum((1,2)),3*(tr[:,:,:,2]>2).sum((1,2))))
        records=[r for r in daily if (r['world'],r['arm'])==(w,arm)]
        np.testing.assert_array_equal(days,[r['day'] for r in records])
        for i,k in enumerate(('air_m3','nh4_min','do_min')):
            np.testing.assert_allclose(val[:,i],[float(r[k]) for r in records])
            values[arm,k]=val[:,i]
    for row in [r for r in effects if r['world']==w]:
        k=row['metric']
        val=values[row['arm'],k]
        diff=val-values[row['ref'],k]
        np.testing.assert_allclose([val.mean(),diff.mean(),*np.percentile(weights@diff/90,[2.5,97.5])],
            [float(row[k]) for k in ('average','delta','low','high')],atol=1e-8)
    print(w,'timing, traces, alarms, date summaries and intervals agree')
