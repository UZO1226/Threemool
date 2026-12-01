"""Audit the trigger and shifted exposure, then compare complete daily outcomes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


def outcomes(log):
    return np.column_stack([.25*log["air"].sum(axis=1),
                            15*(log["nh4"]>4).sum(axis=1),15*(log["max_do"]>2).sum(axis=1)])


def read(path):
    with np.load(path) as f:
        return dict(f)


def run(root,out):
    rows=[]
    exposure=[]
    for p,s,m in product((108,148),range(10,15),("raw","refit")):
        source=root/"e201"/m/f"p{p}_s{s}"/"shield_actor_1000.npz"
        base=read(source)
        delayed=read(root/"e257_delayed"/m/f"p{p}_s{s}.npz")
        feedback=read(out/m/f"p{p}_s{s}_feedback.npz")
        swap=read(out/m/f"p{p}_s{s}_swap.npz")
        dates=np.unique(base["day"])
        expected=np.zeros_like(feedback["cut"])
        expected[:,16:]=(feedback["nh4"][:,15:-1].astype(np.float32)<3.5)&(
            feedback["max_do"][:,15:-1].astype(np.float32)>1.8)
        np.testing.assert_array_equal(expected,feedback["cut"])
        for log in (delayed,feedback,swap):
            for k in ("day","member"):
                np.testing.assert_array_equal(log[k],base[k])
            for k in ("air","nh4","max_do"):
                np.testing.assert_array_equal(log[k][:,:16],base[k][:,:16])
        for chunk in (dates[:20],dates[20:]):
            for i,date in enumerate(chunk):
                src=base["day"]==chunk[(i-1)%len(chunk)]
                dst=base["day"]==date
                np.testing.assert_array_equal(base["member"][src],base["member"][dst])
                np.testing.assert_array_equal(feedback["cut"][src],swap["cut"][dst])
        test=np.isin(base["day"],dates[20:])
        values=outcomes(feedback)[test]
        for label,ref in (("original",base),("shifted",swap),("always_delayed",delayed)):
            compare=outcomes(ref)[test]
            air,nh,do=(values-compare).mean(axis=0)
            gain=-100*air/compare[:,0].mean()
            passed=(gain>=.5 if label=="original" else air<=-1) and nh<=0 and do<=0
            rows.append(dict(prefix=p,seed=s,model=m,reference=label,air=air,nh=nh,do=do,saving_pct=gain,passed=passed))
        cut=feedback["cut"][test,16:]
        exposure.append(dict(prefix=p,seed=s,model=m,n=cut.size,active=cut.sum(),
                             active_days=np.unique(base["day"][test][cut.any(axis=1)]).size))
    df=pd.DataFrame(rows)
    df.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(exposure).to_csv(out/"exposure.csv",index=False)
    result=df.groupby(["seed","reference"]).passed.all().unstack()
    result["joint"]=result.original&result.shifted
    result.to_csv(out/"verdict.csv")
    print(result.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.root,a.out)
