"""Independently enumerate feasible vertices and reconstruct the paired resampling."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from water_budget import HERE, ROOT, OUT, TABLES


def enumerated(points, cap):
    volume = []
    for n in (1,2,3):
        for selected in combinations(range(5),n):
            pts = points[list(selected)]
            for active in combinations(range(2),n-1):
                eq = np.vstack([np.ones(n),pts[:,1:][:,list(active)].T])
                if np.linalg.matrix_rank(eq)<n:
                    continue
                w = np.linalg.solve(eq,np.r_[1.,cap[list(active)]])
                if w.min() >= -1e-10 and ((w@pts[:,1:])<=cap+1e-7).all():
                    volume.append(w@pts[:,0])
    return min(volume,default=np.nan)


def main():
    table = pd.read_csv(TABLES/"summary.csv").set_index("prefix")
    verdict = json.loads((TABLES/"verdict.json").read_text())
    splits = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    excluded=set(splits["val"]+splits["test"])
    for start in (21,49,77,105,133,161):
        excluded.update(splits["train"][start:start+7])
    with np.load(OUT/"solutions.npz") as z:
        for prefix in (108,148):
            source = ROOT/f"e139/main/prefix{prefix}"
            group = json.loads((source/"prepared/manifest.json").read_text())["val"]
            assert group==splits["train"][prefix:prefix+40]
            idx = np.array([i for i,day in enumerate(group) if day not in excluded])
            days = np.array(group)[idx]
            np.testing.assert_array_equal(days,z[f"p{prefix}_days"])
            ids = (idx[:,None]*5+np.arange(5)).ravel()
            panel = np.empty((5,len(days),2,5,3))
            for s in range(5):
                for a,arm in enumerate(("base","base_risk")):
                    for k,scale in enumerate((800,900,1000,1100,1250)):
                        with np.load(source/f"evaluated/seed_{s+10}/{arm}_{scale}.npz") as raw:
                            nh=raw["states"][ids,:,0]
                            do=raw["states"][ids,:,2:].max(2)
                            volume=raw["air"][ids].sum(1)/4
                        episode=np.column_stack([volume,15*(nh>4).sum(1),15*(do>2).sum(1)])
                        panel[s,:,a,k]=episode.reshape(-1,5,3).mean(1)
            native=panel[:,:,0,2]
            np.testing.assert_allclose(native,z[f"p{prefix}_origin"])
            actual=z[f"p{prefix}_outcome"]
            weights=z[f"p{prefix}_weights"]
            checked=np.empty(actual.shape[:-1])
            for s in range(5):
                for d in range(len(days)):
                    caps=native[s,d,1:]
                    for a,points in enumerate(panel[s,d]):
                        checked[s,d,a]=enumerated(points,caps)
                        w=weights[s,d,a]
                        if np.isfinite(checked[s,d,a]):
                            assert abs(w.sum()-1)<1e-8 and w.min()>=-1e-8
                            np.testing.assert_allclose(w@points,actual[s,d,a],atol=1e-6)
                            assert (actual[s,d,a,1:]<=caps+1e-7).all()
                        else:
                            assert np.isnan(w).all()
            np.testing.assert_allclose(checked,actual[...,0],atol=1e-6)
            common=np.isfinite(checked[:,:,1]).all(0)
            np.testing.assert_array_equal(common,z[f"p{prefix}_common"])
            offsets=(days.astype("datetime64[D]")-np.datetime64(days[0])).astype(int)
            span=offsets[-1]+1
            dr,sr=np.random.default_rng(1121),np.random.default_rng(198)
            draws=[]
            for b in range(400):
                seeds=np.arange(5)
                counts=np.ones(len(days),int)
                if b:
                    starts=dr.integers(span,size=(span+3)//4)
                    sample=[(j+t)%span for j in starts for t in range(4)][:span]
                    counts=np.bincount(sample,minlength=span)[offsets]
                    seeds=sr.integers(5,size=5)
                di=np.repeat(np.flatnonzero(common),counts[common])
                if not di.size:
                    draws.append(np.nan)
                    continue
                b_air,r_air=checked[seeds][:,di].mean((0,1))
                draws.append(100*(b_air-r_air)/b_air)
            np.testing.assert_allclose(draws,z[f"p{prefix}_saving"],atol=1e-7)
            draws=np.asarray(draws)
            valid=np.isfinite(draws[1:])
            ci=np.percentile(draws[1:][valid],[2.5,97.5]) if valid.any() else [np.nan,np.nan]
            if common.any():
                b,r=actual[:,common].mean((0,1))
                target=native[:,common].mean((0,1))
                exp=[target[0],b[0],r[0],draws[0],*ci,*target[1:],*b[1:],*r[1:]]
                np.testing.assert_allclose(exp,table.loc[prefix],atol=1e-7)
            res=verdict[str(prefix)]
            assert res["feasible_by_seed"]==np.isfinite(checked[:,:,1]).sum(1).tolist()
            assert res["common"]==common.sum() and res["valid_draws"]==valid.sum()
            enough=common.mean()>=.8 and valid.all()
            assert res["passed"]==(bool(draws[0]>=1 and ci[0]>0) if enough else None)
    print("Verified 100 raw files, 620 LP optima or infeasibilities by vertex enumeration, shared mixture ceilings, resampled ratios and decisions.")


if __name__=="__main__":
    main()
