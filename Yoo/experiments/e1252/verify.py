from pathlib import Path
import csv
import sys
import numpy as np

out=Path(sys.argv[1])
with (out/'scores.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==12
for world in ['v11','past148']:
    with np.load(out/f'{world}.npz') as data:
        assert len(set(data['day'])) == 33
        records={}
        for arm in ('A','B','Y'):
            p=data[arm]
            assert p.shape==(165,95,3) and np.isfinite(p).all()
            assert p[:,:,0].min()>=0 and p[:,:,0].max()<=9000
            for period,s in [('early',p[:80]),('late',p[80:])]:
                n=len(s)
                records[arm,period]=[s[:,:,0].sum()/n/4,
                    15*np.count_nonzero(s[:,:,1]>4)/n,15*np.count_nonzero(s[:,:,2]>2)/n]
        for row in (r for r in rows if r['world']==world):
            a=records[row['arm'],row['period']]
            b=records[row['ref'],row['period']]
            values=[100*(b[0]-a[0])/b[0],a[1]-b[1],a[2]-b[2]]
            np.testing.assert_allclose(values,[float(row[k]) for k in ('saved_pct','nh4_delta','do_delta')],rtol=0,atol=1e-9)
            assert (row['passed']=='True')==(values[0]>=1 and values[1]<=0 and values[2]<=0)
print('Recomputed 12 paired contrasts from raw flow, NH4 and DO arrays.')
