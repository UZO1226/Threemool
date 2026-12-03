"""Check every projected schedule against the optimality conditions and raw sensors."""
import numpy as np
import pandas as pd
from timing import NAMES, OUT, SOURCE, TABLES, WORLDS, allowed_days, old

def main():
    days = allowed_days()
    _, records = old.load_development(None)
    all_daily = np.empty((2,8,5,33,3))
    for w, world in enumerate(WORLDS):
        for s in range(8):
            filename = f"{world}_{s}.npz"
            with np.load(OUT/filename) as z, np.load(SOURCE/filename) as src:
                np.testing.assert_array_equal(z["days"],days)
                np.testing.assert_array_equal(z["arms"],NAMES)
                arr = z["values"]
                source = src["values"][[2,5,0,6],:,:,:3]
            assert arr.shape == (5,165,95,3) and np.isfinite(arr).all()
            air = arr[:4,...,0]
            assert air.min() >= -1e-8 and air.max() <= 9000+1e-8
            diff = air - source[...,0]
            interior = (air>1e-7) & (air<9000-1e-7)
            assert interior.any(-1).all()
            shift = (diff*interior).sum(-1,keepdims=True)/interior.sum(-1,keepdims=True)
            np.testing.assert_allclose(air,(source[...,0]+shift).clip(0,9000),atol=1e-7,rtol=0)
            logged = np.repeat(np.stack([records[d]["air"][:95].clip(0,9000) for d in days]),5,axis=0)
            np.testing.assert_allclose(air.sum(-1)/4,np.tile(.99*logged.sum(-1)/4,(4,1)),atol=1e-7,rtol=0)
            np.testing.assert_allclose(arr[-1],source[-1],atol=1e-8,rtol=0)
            np.testing.assert_allclose(arr[-1,:,:,0],logged,atol=1e-8,rtol=0)
            a,n,d = arr.reshape(5,33,5,95,3).transpose(4,0,1,2,3)
            all_daily[w,s] = np.stack([a.sum((2,3))/20,(n>4).sum((2,3))*3,(d>2).sum((2,3))*3],axis=-1)
            if s == 0:
                env = old.HistoryEnv({days[0]:records[days[0]]},old.fast.Dynamics(old.WORLDS[world]/"surrogate.pkl"))
                env.reset([(days[0],0)]*5)
                for t in range(95):
                    env.step(arr[:,0,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],arr[:,0,t,1],rtol=0,atol=1e-8)
                    np.testing.assert_allclose(env.state[:,2:].max(1),arr[:,0,t,2],rtol=0,atol=1e-8)
    seeds = pd.read_csv(TABLES/"seeds.csv")
    assert len(seeds)==56 and not seeds.duplicated(["arm","ref","seed"]).any()
    for row in seeds.itertuples():
        change = (all_daily[:,row.seed,NAMES.index(row.arm)]-all_daily[:,row.seed,NAMES.index(row.ref)]).mean(1)[:,1:]
        flags = (change<=0 if row.ref=="record" else change<0).all(0)
        assert (row.nh4,row.do,row.joint)==(*flags,flags.all())
    offsets = (np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
    span = offsets[-1]+1
    rd,rs = np.random.default_rng(1121),np.random.default_rng(198)
    draws = [all_daily.mean((1,3))]
    for _ in range(399):
        starts = rd.integers(span,size=(span+3)//4)
        sampled = [(i+j)%span for i in starts for j in range(4)][:span]
        index = [k for i in sampled for k in np.flatnonzero(offsets==i)]
        draws.append(np.take(np.take(all_daily,rs.integers(8,size=8),axis=1),index,axis=3).mean((1,3)))
    draws = np.stack(draws)
    for row in pd.read_csv(TABLES/"contrasts.csv").itertuples():
        metric = ["air_m3","nh4_min","do_min"].index(row.metric)
        series = draws[:,WORLDS.index(row.world),:,metric]
        delta = series[:,NAMES.index(row.arm)]-series[:,NAMES.index(row.ref)]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],[delta[0],*np.quantile(delta[1:],[.025,.975])],atol=1e-7,rtol=0)
    print("13200 paths, 10560 constrained schedules, logged air, reference water, 56 seed decisions and 399 resamples verified.")
    print("All five paths for first day, first member and seed zero checked with original sklearn dynamics in both models.")

if __name__ == "__main__":
    main()
