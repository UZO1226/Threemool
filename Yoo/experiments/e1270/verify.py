"""Independently reconstruct crossing, forced interval, episode metrics and resampling."""
import csv
import numpy as np
from report import root,out

def read(file):
    with (out/file).open() as stream:
        return list(csv.DictReader(stream))

daily,effects,events=map(read,['daily.csv','effects.csv','events.csv'])
assert len(daily)==1080 and len(effects)==60
with np.load(root/'e1260/locked.npz') as z:
    blocks=z['blocks'][23:]
rng=np.random.default_rng(0)
weights=np.zeros((3000,90),int)
for b in np.unique(blocks):
    pool=np.flatnonzero(blocks==b)
    sample=rng.choice(pool,(3000,len(pool)))
    for i,row in enumerate(sample):
        weights[i]+=np.bincount(row,minlength=90)
for world in ('v11','past148'):
    with np.load(root/'e1268'/f'{world}.npz') as z:
        initial,base=z['initial'],z['trace'][0]
    with np.load(root/'e1269'/f'{world}_oracle.npz') as z:
        archived=z['trace']
    with np.load(out/f'{world}.npz') as z:
        leads,traces,starts,ends,days=[z[k] for k in ('lead','trace','start','event','day')]
    np.testing.assert_array_equal(leads,[0,15,30,45,60])
    np.testing.assert_array_equal(traces[-1],archived)
    vals={}
    recs={(int(r['member']),r['day'],r['lead']):r for r in events if r['world']==world}
    assert len(recs)==6*sum(ends>=0)
    for ep in range(len(base)):
        nh=np.r_[initial[ep],base[ep,:,1]]
        times=[e for e in range(15,91) if nh[e]<=4<nh[e+1]]
        ev=times[0] if times else -1
        assert ev==ends[ep]
        sensed=nh.astype(np.float32)
        seen=next((e+1 for e in range(15,91) if sensed[e]<=4<sensed[e+1]),-1)
        for a,lead in enumerate(leads):
            st=seen if lead==0 else ev+1-int(lead)//15 if ev>=0 else -1
            assert starts[a,ep]==st
            tr=traces[a,ep]
            stop=95 if st<0 else st
            np.testing.assert_array_equal(tr[:stop],base[ep,:stop])
            if st>=0:
                assert np.all(tr[st:st+4,0]==9000) and st+4<=95
            if ev>=0:
                r=recs[ep%5,days[ep//5],str(lead)]
                assert int(r['prevented'])==int(tr[ev,1]<=4)
                assert int(r['next_hour_min'])==sum(15 for j in range(ev+1,ev+5) if tr[j,1]>4)
                assert int(r['start'])==st
                volume=sum((tr[j,0]-base[ep,j,0])/4 for j in range(st,st+4)) if st>=0 else 0.
                np.testing.assert_allclose(float(r['pulse_extra_m3']),volume)
    for name,tr in [('reference',base)]+[(str(k),tr) for k,tr in zip(leads,traces)]:
        for col,k in enumerate(('air_m3','nh4_min','do_min')):
            x=tr[:,:,col].reshape(90,5,95)
            val=x.sum((1,2))/20 if col==0 else (x>(4 if col==1 else 2)).sum((1,2))*3
            rec=[r for r in daily if r['world']==world and r['lead']==name]
            np.testing.assert_array_equal(days,[r['day'] for r in rec])
            np.testing.assert_allclose(val,[float(r[k]) for r in rec])
            vals[name,k]=val
    for r in [r for r in effects if r['world']==world]:
        d=vals[r['lead'],r['metric']]-vals[r['baseline'],r['metric']]
        np.testing.assert_allclose([d.mean(),*np.percentile(weights@d/90,[2.5,97.5])],
                                   [float(r[k]) for k in ('delta','low','high')],atol=1e-8)
    print(world,'passed',len(base),'paths and',sum(ends>=0),'event paths')
