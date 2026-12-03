"""Regression-adjust matched air effects without changing water forecasts."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e452"))
import shrink

model,effect,stable,direct=shrink.model,shrink.effect,shrink.stable,shrink.direct
PROJECT="e457_adjusted_paired_air"


class AdjustedAir:
    def __init__(self):
        self.fits={}

    def coefficients(self,bank,keep,bit):
        key=id(bank),keep.tobytes(),bit
        if key not in self.fits:
            x=bank.features[keep,bit]
            days,counts=np.unique(bank.day[keep],return_counts=True)
            assert len(days)>1 and (counts==5).all()
            center,scale=x.mean(0),x.std(0)
            scale[scale<1e-8]=1.
            z=(x-center)/scale
            y=(bank.remainder[keep,:,:,0]-bank.remainder[keep,:1,:,0]).reshape(len(keep),-1)
            intercept=y.mean(0)
            regularized=z.T@z+5*np.eye(z.shape[1])
            cross=z.T@(y-intercept)
            beta=np.linalg.solve(regularized,cross)
            np.testing.assert_allclose(regularized@beta,cross,atol=1e-6,rtol=1e-9)
            self.fits[key]=center,scale,intercept,beta
        return self.fits[key]

    def estimate(self,bank,keep,query,cost,method):
        d,volume=effect.estimate(bank,keep,query,cost,"anchored")
        if len(np.unique(bank.day[keep]))<=1:
            return d,volume
        baseline=d[0,:,0].copy()
        water=d[...,1:].copy()
        for bit in range(2):
            subset=model.FIRST==bit
            neighbors=model.neighbors_for(bank,keep,query,bit,10)
            center,scale,intercept,beta=self.coefficients(bank,keep,bit)
            averaged=bank.features[neighbors,bit].mean(0)
            linear=(intercept+((query[bit]-center)/scale)@beta).reshape(-1,2)[subset]
            neighbor_air=bank.remainder[neighbors,...,0]
            empirical=(neighbor_air[:,subset]-neighbor_air[:,:1]).mean(0)
            immediate=cost[bit,:,0]-cost[0,:,0]
            np.testing.assert_allclose(d[subset,:,0],baseline+empirical+immediate,atol=2e-8,rtol=0)
            if method=="adjusted":
                value=empirical+(((query[bit]-averaged)/scale)@beta).reshape(-1,2)[subset]
                neighbor_fit=(intercept+((averaged-center)/scale)@beta).reshape(-1,2)[subset]
                np.testing.assert_allclose(value,linear+(empirical-neighbor_fit),atol=1e-8,rtol=1e-12)
            else:
                assert method=="regression"
                value=linear
            d[subset,:,0]=baseline+immediate+value
        np.testing.assert_array_equal(d[...,1:],water)
        np.testing.assert_array_equal(d[0,:,0],baseline)
        return d,volume

    def select(self,banks,eligible,query,cost,method):
        if not all(len(k) for k in eligible):
            return 0,None
        values,predictions=[],[]
        for bank,keep in zip(banks,eligible):
            d,volume=self.estimate(bank,keep,query,cost,method)
            predictions.append(d)
            scaled=d.copy()
            scaled[...,0]*=100/volume
            values.append((scaled-stable.LIMIT)/stable.UNIT)
        _,(i,)=direct.best_index(np.concatenate(values,axis=1))
        return int(direct.IDS[i]),predictions


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        shrink.run(a.root,a.seed,a.smoke,build=model.build,selector=AdjustedAir().select,project_name=PROJECT,
                   methods=("regression","adjusted"),audit_baseline=True)
    else:
        for name in ("metrics","cost_error"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            if name=="metrics":
                d.to_csv(HERE/"metrics.csv",index=False)
                d.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            else:
                fields=[*direct.MEASURES,"air_contrast_mae"]
                d.groupby(["seed","stage","world","method","end"])[fields].mean().to_csv(HERE/"cost_mae.csv")
