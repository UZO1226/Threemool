"""Factorially reveal the neutral air, NH4 exceedance, DO exceedance and mean NH4 references."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e432"))
import balance

def source(stage,seed,world,kind):
    key="estimated" if kind==0 else "exact"
    rows=original_routes.query('stage==@stage and seed==@seed and world==@world and current==@key and carry=="reset"')
    scores=original_metrics.query('stage==@stage and seed==@seed and world==@world and current==@key and carry=="reset"')
    return rows.set_index(["day","member"]),scores.set_index("end")


def run(root,seed,stage,historical,records):
    for world in balance.prior.pi.WORLDS:
        c=balance.prior.load(root,seed,stage,world)
        neutral=balance.contrast.physical(c.neutral)
        predicted,_,_=balance.references(c,historical,neutral)
        cost=balance.contrast.physical(c.paths[balance.IDS]).swapaxes(0,1)
        rows=np.arange(len(c.day))
        for reveal in range(16):
            bits=(reveal & (1<<np.arange(4)))!=0
            reference=np.where(bits,neutral,predicted)
            matrix=balance.difference(cost,reference[:,None])
            ids=np.array([balance.choose(g) if active else 0 for g,active in zip(matrix,c.code)])
            masks=balance.IDS[ids]
            tag=dict(seed=seed,stage=stage,world=world,reveal=reveal)
            if reveal in (0,15):
                old,physical=source(stage,seed,world,reveal)
                np.testing.assert_array_equal(masks,old.loc[list(zip(c.day,c.member)),"mask"].to_numpy())
            for i,mask in enumerate(masks):
                records["choices"].append(dict(**tag,day=c.day[i],member=c.member[i],mask=mask))
            measured=balance.contrast.physical(c.paths[masks,rows]).mean(axis=0)
            np.testing.assert_allclose(measured,cost[rows,ids].mean(axis=0),atol=1e-9,rtol=0)
            for j,end in enumerate(balance.ENDS):
                result=balance.veto.stats(measured[j],neutral.mean(axis=0)[j])
                if reveal in (0,15):
                    columns=["saving_pct",*balance.NAMES]
                    np.testing.assert_allclose([result[k] for k in columns],physical.loc[end,columns].to_numpy(float),atol=1e-8,rtol=0)
                records["metrics"].append(dict(**tag,end=end,**result))
    print(seed,stage,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    original_routes=pd.read_csv(HERE.parent/"e432/routes.csv")
    original_metrics=pd.read_csv(HERE.parent/"e432/metrics.csv")
    data={"choices":[],"metrics":[]}
    for seed in ([10] if args.smoke else range(10,15)):
        bank=balance.bank(args.root,seed)
        for stage in (["fit"] if args.smoke else ("fit","check")):
            run(args.root,seed,stage,bank,data)
    if not args.smoke:
        for name,rows in data.items():
            table=pd.DataFrame(rows)
            table.to_csv(HERE/f"{name}.csv",index=False)
        by_seed=pd.DataFrame(data["metrics"]).groupby(["reveal","seed","stage"]).half.all().unstack()
        by_seed["joint"]=by_seed.fit & by_seed.check
        by_seed.to_csv(HERE/"by_seed.csv")
        summary=by_seed.groupby(level="reveal").sum()
        passes=set(summary.index[summary.joint>=4])
        summary["minimal"]=[i in passes and not any(j!=i and i&j==j for j in passes) for i in summary.index]
        summary["exact"]=[",".join(k for bit,k in enumerate(balance.NAMES) if i & (1<<bit)) or "none" for i in summary.index]
        summary.to_csv(HERE/"summary.csv")
