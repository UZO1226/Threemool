"""Audit membership, every scheduled command and independent decompositions from raw paths."""
import numpy as np
import pandas as pd
from replay_times import TABLES,OUT,WORLDS,SOURCES,SCHEDULES,old,allowed_days


def main():
    days = allowed_days()
    _,records = old.load_development(None)
    init = np.repeat([records[d]['state'][0,0] for d in days],5)
    daily = np.empty((2,8,33,6,3))
    freq = np.empty((2,8,2))
    for w,world in enumerate(WORLDS):
        for s in range(8):
            name = f'{world}_{s}.npz'
            with np.load(OUT/name) as z:
                np.testing.assert_equal(z['days'],days)
                np.testing.assert_equal(z['schedules'],SCHEDULES)
                v = z['values']
                masks = z['high']
            assert v.shape==(6,165,95,3) and np.isfinite(v).all()
            with np.load(old.root/'e1210'/name) as n,np.load(old.root/'e1214'/name) as a:
                raw = (n['values'][2,...,:3],a['values'][0,...,:3])
            for j,endpoint in enumerate(raw):
                np.testing.assert_allclose(endpoint,v[j],atol=1e-8,rtol=0)
            for j,source in enumerate((1,0)):
                mask = masks[j]
                assert not mask[:,0].any()
                np.testing.assert_equal(mask[:,1:],raw[source][:,:-1,1]>init[:,None]+1)
                freq[w,s,j] = mask.mean()
                for arm,selection in [(2+2*j,mask),(3+2*j,~mask)]:
                    candidate = v[arm,...,0]
                    np.testing.assert_allclose(candidate[selection],raw[1][...,0][selection],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(candidate[~selection],raw[0][...,0][~selection],atol=1e-8,rtol=0)
            air,nh,do = v.transpose(3,0,1,2)
            ep = np.stack([air.sum(-1)*.25,15*(nh>4).sum(-1),15*(do>2).sum(-1)],axis=-1)
            daily[w,s] = ep.reshape(6,33,5,3).mean(2).transpose(1,0,2)
            if s==0:
                env = old.HistoryEnv({days[0]:records[days[0]]},old.fast.Dynamics(old.WORLDS[world]/'surrogate.pkl'))
                env.reset([(days[0],0)]*6)
                for t in range(95):
                    env.step(v[:,0,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],v[:,0,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),v[:,0,t,2],atol=1e-8,rtol=0)
    df = pd.read_csv(TABLES/'seed_cells.csv')
    assert len(df)==32 and not df.duplicated(['world','mask','seed']).any()
    for row in df.itertuples():
        w,j,s = WORLDS.index(row.world),SOURCES.index(row.mask),row.seed
        x = daily[w,s].mean(0)[:,1]
        n,a = x[:2]
        h,l = x[2+2*j:4+2*j]
        contribution = (h-l+a-n)/2
        total = a-n
        share = freq[w,s,j]
        np.testing.assert_allclose([row.fraction,row.total_nh,row.high_nh],[share,total,contribution],atol=1e-7)
        flags = total>0,2*contribution>total,contribution>total*share
        assert (row.positive,row.majority,row.concentrated,row.pass_cell)==(*flags,all(flags))
    np.testing.assert_array_equal(df.groupby('seed').pass_cell.all(),pd.read_csv(TABLES/'seeds.csv').set_index('seed').passed.sort_index())
    offsets = (np.array(days,'datetime64[D]')-np.datetime64(days[0])).astype(int)
    span = offsets[-1]+1
    rd,rs = np.random.default_rng(1121),np.random.default_rng(198)
    draws = [daily.mean((1,2))]
    for _ in range(399):
        starts = rd.integers(span,size=(span+3)//4)
        sample = [(i+j)%span for i in starts for j in range(4)][:span]
        ix = [k for i in sample for k in np.flatnonzero(offsets==i)]
        draws.append(np.take(np.take(daily,rs.integers(8,size=8),axis=1),ix,axis=2).mean((1,2)))
    mat = np.stack(draws)
    for r in pd.read_csv(TABLES/'effects.csv').itertuples():
        x = mat[:,WORLDS.index(r.world),:,['air_m3','nh4_min','do_min'].index(r.metric)].T
        n,a = x[:2]
        j = SOURCES.index(r.mask)
        h,l = x[2+2*j:4+2*j]
        high = .5*(a-n+h-l)
        ds = {'total':a-n,'high':high,'other':a-n-high,'interaction':(a-l)-(h-n),'high_first':h-n,'high_last':a-l}
        d = ds[r.effect]
        np.testing.assert_allclose([r.delta,r.lo,r.hi],[d[0],*np.quantile(d[1:],[.025,.975])],atol=1e-7,rtol=0)
    print('Verified 15840 paths, both original endpoints, all time masks and mixed commands, 32 seed cells, 8 joint gates and 399 resamples. Original sklearn transition checked for first episode of seed zero, all six schedules and both worlds.')


if __name__=='__main__':
    main()
