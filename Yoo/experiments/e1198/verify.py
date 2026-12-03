"""Rebuild curves from timestamp records and explicit randomized mixtures at equal volume."""
import json
import numpy as np
import pandas as pd
from daily_air import HERE, ROOT, OUT, TABLES, METRICS


def equality(points, grid):
    air = np.unique(points[:,0])
    values = np.stack([points[points[:,0]==x,1:4].mean(0) for x in air])
    right = np.searchsorted(air,grid).clip(1,len(air)-1)
    left = right-1
    p = (grid-air[left])/(air[right]-air[left])
    assert ((p>=-1e-10)&(p<=1+1e-10)).all()
    np.testing.assert_allclose((1-p)*air[left]+p*air[right],grid)
    return ((1-p[:,None])*values[left]+p[:,None]*values[right]).mean(0)


def compare(arms):
    lo = max(a[:,0].min() for a in arms)
    hi = min(a[:,0].max() for a in arms)
    if hi <= lo:
        return [lo,hi], np.full(3,np.nan)
    grid = np.linspace(lo,hi,21)
    return [lo,hi], equality(arms[1],grid)-equality(arms[0],grid)


def main():
    table = pd.read_csv(TABLES/"summary.csv").set_index(["prefix","metric"])
    results = json.loads((TABLES/"verdict.json").read_text())
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    banned=set(split["train"][21:28]+split["train"][49:56]+split["train"][77:84]+split["train"][105:112]+split["train"][133:140]+split["train"][161:168]+split["val"]+split["test"])
    with np.load(OUT/"daily_air.npz") as out:
        for prefix in (108,148):
            base=ROOT/f"e139/main/prefix{prefix}"
            dates=json.loads((base/"prepared/manifest.json").read_text())["val"]
            assert dates==split["train"][prefix:prefix+40]
            indices=[i for i,d in enumerate(dates) if d not in banned]
            days=np.array(dates)[indices]
            np.testing.assert_array_equal(days,out[f"p{prefix}_days"])
            panel=np.empty((5,len(days),2,5,4))
            for s in range(5):
                for a,arm in enumerate(("base","base_risk")):
                    for k,scale in enumerate((800,900,1000,1100,1250)):
                        with np.load(base/f"evaluated/seed_{10+s}/{arm}_{scale}.npz") as z:
                            ids=(np.array(indices)[:,None]*5 + np.arange(5)).ravel()
                            air=z["air"][ids]
                            state=z["states"][ids]
                        nh=state[:,:,0]
                        m=np.stack([air.sum(1)/4,15*(nh>4).sum(1),np.maximum(nh-4,0).sum(1)/4,
                                    15*(state[:,:,2:5]>2).any(2).sum(1)],axis=1)
                        panel[s,:,a,k]=m.reshape(-1,5,4).mean(1)
            expected=np.empty((5,len(days),3))
            for s in range(5):
                for d in range(len(days)):
                    bounds,expected[s,d]=compare(panel[s,d])
                    np.testing.assert_allclose(bounds,out[f"p{prefix}_bounds"][s,d])
            np.testing.assert_allclose(expected,out[f"p{prefix}_gaps"],atol=1e-8)
            supported=np.isfinite(expected[:,:,0])
            common=supported.all(0)
            np.testing.assert_array_equal(common,out[f"p{prefix}_common"])
            res=results[str(prefix)]
            assert supported.sum(1).tolist()==res["per_seed"]
            assert res["common"]==common.sum() and res["allowed"]==len(days)
            pooled=np.mean([compare(x[common].mean(0))[1] for x in panel],0) if common.any() else np.full(3,np.nan)
            offsets=(days.astype("datetime64[D]")-np.datetime64(days[0])).astype(int)
            span=offsets[-1]+1
            dr,sr=np.random.default_rng(1121),np.random.default_rng(198)
            boot=[]
            for b in range(400):
                count=np.ones(len(days),int)
                seeds=np.arange(5)
                if b:
                    starts=dr.integers(span,size=(span+3)//4)
                    sample=[(j+t)%span for j in starts for t in range(4)][:span]
                    count=np.bincount(sample,minlength=span)[offsets]
                    seeds=sr.integers(5,size=5)
                day_ids=np.repeat(np.flatnonzero(common),count[common])
                boot.append(expected[seeds][:,day_ids].mean((0,1)) if day_ids.size else np.full(3,np.nan))
            boot=np.array(boot)
            np.testing.assert_allclose(boot,out[f"p{prefix}_draws"],atol=1e-8)
            valid=np.isfinite(boot[1:,0])
            ci=np.quantile(boot[1:][valid],[.025,.975],axis=0) if valid.any() else np.full((2,3),np.nan)
            for k,m in enumerate(METRICS):
                np.testing.assert_allclose(table.loc[prefix,m].to_numpy(),[boot[0,k],*ci[:,k],pooled[k]],atol=1e-8)
            ok=common.mean()>=.8 and valid.all()
            assert res["valid_draws"]==int(valid.sum()) and res["support_ok"]==bool(ok)
            assert res["passed"]==(bool(max(ci[1,0],ci[1,2])<0) if ok else None)
    print("Verified 100 source files, retained days, day and seed support, resource equality, 798 intervals draws, both verdicts.")


if __name__=="__main__":
    main()
