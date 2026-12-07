"""Check which constraints are attainable when a guarded first dose is optional."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import eye, hstack, vstack, csr_matrix

HERE = Path(__file__).resolve().parent
COSTS = ["delta_air","nh","do","mean_nh"]


def feasible(frame, common, two):
    f = frame.copy()
    f["key"] = f.day if common else f.day+"_"+f.member.astype(str)
    keys = sorted(f.key.unique())
    n = len(keys)
    A, b = [], []
    for _,g in f.groupby(["seed","world","end"]):
        for k,limit in zip(COSTS,[-.5,0,0,.05]):
            fields = ["single_"+k, k] if two else ["single_"+k]
            values = g.groupby("key")[fields].sum().reindex(keys,fill_value=0).to_numpy().T.ravel()
            A.append(values / (g.baseline_air.sum()/100 if k=="delta_air" else len(g)))
            b.append(limit)
    mat = csr_matrix(A)
    if two:
        mat = vstack([mat,hstack([eye(n),eye(n)])])
        b.extend(np.ones(n))
    result = milp(np.zeros(mat.shape[1]),integrality=np.ones(mat.shape[1]),bounds=Bounds(0,1),
                  constraints=LinearConstraint(mat,-np.inf,np.array(b)+1e-9),options={"mip_rel_gap":0.})
    if result.status==2:
        return False,"",""
    if not result.success:
        raise RuntimeError(result.message)
    x = np.rint(result.x)
    assert np.max(mat@x-b)<2e-7
    a = np.array(keys)[x[:n].astype(bool)].tolist()
    c = np.array(keys)[x[n:].astype(bool)].tolist() if two else []
    assert not set(a).intersection(c)
    for k in COSTS:
        f[k] = np.select([f.key.isin(a),f.key.isin(c)],[f["single_"+k],f[k]],default=0.)
    g = f.groupby(["seed","world","end"])[COSTS+["baseline_air"]].mean()
    assert (-100*g.delta_air/g.baseline_air >= .5-2e-7).all()
    assert (g.nh<=2e-7).all() and (g["do"]<=2e-7).all() and (g.mean_nh<=.05+2e-7).all()
    return True," ".join(a)," ".join(c)


def main(root):
    rows = []
    for part in ("early","late"):
        f = pd.concat(pd.read_csv(root/"e715_response_branches"/f"s{s}"/f"{part}.csv") for s in range(10,15))
        if part=="early":
            f = f[f.day.isin(sorted(f.day.unique())[20:])]
        for (seed,world),g in f.groupby(["seed","world"]):
            for two in (False,True):
                ok,a,c = feasible(g,False,two)
                rows.append(dict(period=part,seeds=str(seed),world=world,two=two,ok=ok,once=a,twice=c))
        for subset in combinations(range(10,15),4):
            ok,a,c = feasible(f[f.seed.isin(subset)],True,True)
            rows.append(dict(period=part,seeds=" ".join(map(str,subset)),world="common",two=True,ok=ok,once=a,twice=c))
    df = pd.DataFrame(rows)
    df.to_csv(HERE/"feasibility.csv",index=False)
    print(df.groupby(["world","two","period"]).ok.sum())
    print(df[df.world!="common"].groupby(["two","seeds"]).ok.all().groupby("two").sum())
    print("common four-seed groups in both periods",df[df.world=="common"].groupby("seeds").ok.all().sum())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    main(cli.parse_args().root)
