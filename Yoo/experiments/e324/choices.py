"""Compare selected timing grids with actual day-level schedules shared by the two plants."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = "e324_interleaved_starts"
METHODS = ("interleaved","phase","coarse","shifted")


def extract(root,seed,stage):
    folder=root/PROJECT/f"s{seed}"
    with np.load(folder/f"rules_{stage}.npz") as rules:
        days=rules["day"]
        grids={m:rules[m][:,0].astype(int) for m in METHODS}
    codes={}
    for method in METHODS:
        for world in ("raw","refit"):
            with np.load(folder/stage/world/(method+".npz")) as trace:
                np.testing.assert_array_equal(trace["day"],np.repeat(days,5))
                code=trace["code"][::5]
                np.testing.assert_array_equal(trace["code"],np.repeat(code,5))
            if world=="raw":
                codes[method]=code
            else:
                np.testing.assert_array_equal(code,codes[method])
    # Each decision window serves the same five daily plant members. Development scores only the latter 20 dates.
    start=20 if stage in ("early","late") else 0
    rows=[]
    for i in range(start,len(days)):
        c={m:int(codes[m][i]) for m in METHODS}
        primary=c["interleaved"]
        act=primary>0
        half_slot=(primary-1)//3 if act else None
        grid=grids["interleaved"][i]
        if grid in (0,1):
            assert primary==c["phase"]
        if act and grid!=2:
            assert half_slot%2==grid
        rows.append(dict(seed=seed,stage=stage,day=days[i],grid=("coarse","shifted","both")[grid],
                         **c,executed=act,intermediate_start=act and half_slot%2==1,
                         final_start=act and half_slot==13,changed_vs_phase=primary!=c["phase"],
                         changed_vs_coarse=primary!=c["coarse"]))
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stages",nargs="+",choices=["fit","check","early","late"])
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(10,15)))
    args=p.parse_args()
    result=pd.concat([extract(args.root,s,st) for s in args.seeds for st in args.stages],ignore_index=True)
    print(result.to_csv(index=False),end="")
