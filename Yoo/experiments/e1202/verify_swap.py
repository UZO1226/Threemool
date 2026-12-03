"""Reconstruct tables directly from raw actions and states and a separate bootstrap."""
import json
import numpy as np
import pandas as pd
from swap import HERE, PREFIXES, TABLES, path


def main():
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    exclude = {d for start in (21,49,77,105,133,161) for d in split["train"][start:start+7]}
    days = [d for d in split["train"][148:188] if d not in exclude]
    assert len(days)==33 and not set(days).intersection(split["test"]+split["val"])
    calendar = (np.array(days,"datetime64[D]")-np.datetime64(days[0])).astype(int)
    span = calendar[-1]+1
    meter = pd.read_csv(HERE.parent/"e139/replay.csv").query("prefix==148").set_index("day").loc[days,"air_m3"].to_numpy()
    levels = pd.read_csv(TABLES/"levels.csv").set_index(["world","actor","scorer"],verify_integrity=True)
    gaps = pd.read_csv(TABLES/"contrasts.csv").set_index(["world","contrast","fixed"],verify_integrity=True)
    gates = pd.read_csv(TABLES/"gates.csv").set_index("world",verify_integrity=True)
    assert (len(levels),len(gaps),len(gates))==(12,8,2)
    date_rng,seed_rng = np.random.default_rng(1121),np.random.default_rng(198)
    samples = []
    for _ in range(399):
        starts = date_rng.integers(span,size=(span+3)//4)
        idx = [(i+k)%span for i in starts for k in range(4)][:span]
        dates_idx = np.repeat(np.arange(33),np.bincount(idx,minlength=span)[calendar])
        samples.append((seed_rng.integers(5,size=5),dates_idx))
    for world in PREFIXES:
        panel = {}
        for actor in PREFIXES:
            for reg in (0,*PREFIXES):
                rows = []
                for seed in range(10,15):
                    with np.load(path(actor,reg,world,seed)) as z:
                        np.testing.assert_array_equal(z["days"],days)
                        air,state = z["air"],z["states"]
                        assert air.shape==(165,95) and state.shape==(165,95,5)
                        assert np.isfinite(state).all() and ((air>=0)&(air<=9000)).all()
                        volume = air.mean(1)*23.75
                        nh = (state[:,:,0]>4).mean(1)*1425
                        do = (state[:,:,2:].max(2)>2).mean(1)*1425
                        v = np.stack((volume,nh,do),axis=1).reshape(33,5,3).mean(1)
                        v[:,0] = 100*v[:,0]/meter
                        rows.append(v)
                panel[actor,reg] = np.stack(rows)
                np.testing.assert_allclose(panel[actor,reg].mean((0,1)),levels.loc[world,actor,reg],atol=1e-8)
        for label in ("scorer108_minus148","selection_gain_actor108_minus148"):
            for fixed in PREFIXES:
                if label.startswith("scorer"):
                    delta = panel[fixed,108]-panel[fixed,148]
                else:
                    delta = panel[108,fixed]-panel[148,fixed]-(panel[108,0]-panel[148,0])
                draws = [delta[s][:,d].mean((0,1)) for s,d in samples]
                mu = delta.mean((0,1))
                lo,hi = np.quantile(draws,[.025,.975],axis=0)
                np.testing.assert_allclose(np.column_stack((mu,lo,hi)).ravel(),gaps.loc[world,label,fixed],atol=1e-8)
                if label.startswith("scorer") and fixed==148:
                    np.testing.assert_array_equal(gates.loc[world],[hi[1]<0,hi[1]<0 and hi[0]<0 and mu[0]<=-1 and hi[2]<=0])
    print("Verified 60 trajectory files including 20 swaps, 12 levels, 8 paired contrasts with 399 resamples, both decisions and date exclusions.")

if __name__=="__main__":
    main()
