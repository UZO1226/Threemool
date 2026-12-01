"""Reuse the registered e192 endpoints before comparing decisions between worlds."""
import argparse
import importlib.util
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("registered_e192_report",HERE.parent/"e192/report.py")
e192=importlib.util.module_from_spec(spec)
spec.loader.exec_module(e192)
MODELS=("raw","interpolated","refit")


def accuracy(root):
    records=[]
    for p in (108,148):
        past=pd.read_csv(root.parent/f"e197/mae_{p}.csv")
        fresh=pd.read_csv(root/f"prefix{p}/refit_mae.csv").assign(model="refit")
        errors=pd.concat([past,fresh]).groupby("model")[["nh","do1","do2","do3"]].mean()
        for model,row in errors.iterrows():
            rel=row/errors.loc["raw"]-1
            records.append(dict(prefix=p,model=model,eligible=(rel.abs()<=.05).all(),**row.to_dict(),
                                **{"relative_"+key:v for key,v in rel.items()}))
    return pd.DataFrame(records)


def evaluate(root,out):
    acc=accuracy(root)
    acc.to_csv(out/"accuracy.csv",index=False)
    rows,means=[],[]
    for model in MODELS:
        for p in (108,148):
            for s in range(10,15):
                folder=(root.parent/"e192" if model=="raw" else root/model)/f"p{p}_s{s}"
                all_arms=pd.concat([e192.read_arm(folder/f"{a}.npz",p,s,a) for a in e192.ARMS])
                byarm=all_arms.groupby("arm")[e192.METRICS].mean()
                means.append(byarm.reset_index().assign(model=model,prefix=p,seed=s))
                contrasts,_=e192.compare(p,s,all_arms)
                for row in contrasts:
                    row["strict_three"]=row["three_metrics"] and row["delta_air_m3"] < -e192.TOL
                    rows.append(dict(model=model,**row))
    full=pd.DataFrame(rows)
    full.to_csv(out/"contrasts.csv",index=False)
    pd.concat(means,ignore_index=True).to_csv(out/"policy_means.csv",index=False)
    original=pd.read_csv(HERE.parent/"e192/contrasts.csv").set_index(["prefix","seed","arm"]).sort_index()
    replay=full[full.model=="raw"].set_index(original.index.names).sort_index()
    for col in original:
        np.testing.assert_allclose(replay[col],original[col],atol=1e-7,rtol=0)
    cols=["nh_improves","joint","three_metrics","strict_three","cost_within"]
    counts=full.groupby(["model","prefix","arm"])[cols].sum().reset_index()
    counts.to_csv(out/"decisions.csv",index=False)
    print(acc.to_string(index=False))
    print(counts.query("arm=='high_cut'").to_string(index=False))
    for arm,g in full.groupby('arm'):
        eligible=acc.groupby('model').eligible.all()
        ok=g[g.model.isin(eligible[eligible].index)].groupby(['prefix','seed']).joint.all().groupby(level=0).sum()
        print(arm,'same seeds across eligible worlds',ok.to_dict())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    evaluate(args.root,args.out)
