"""Certify attainable endpoint constraints for the two complete retain and abstain paths."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e699"))
from confirm import load_pair, LIMIT
from continuations import lottery, solve


def run(root,pilot):
    records, witnesses = [], []
    for seed in ([11] if pilot else range(10,15)):
        for stage in (("fit",) if pilot else ("fit","check")):
            raw,refit = [load_pair(root,seed,stage,w)[:3] for w in ("raw","refit")]
            for i in (0,1):
                np.testing.assert_array_equal(raw[i],refit[i])
            days,members = raw[:2]
            n = len(days)
            for scope,blocks in (("paired",[raw[2],refit[2]]),("raw",[raw[2]]),("refit",[refit[2]])):
                full = np.concatenate([b.reshape(n,2,8) for b in blocks],axis=2)/n
                for target in ("all","air"):
                    cost = full.copy()
                    if target=="air":
                        cost.reshape(n,2,-1,4)[:,:,:,1:] = 0
                    p,dual,hi,lo = lottery(cost)
                    pick = solve(cost)
                    ok = pick is not None
                    assert not ok or hi<=1e-8
                    if ok:
                        test = cost[np.arange(n),pick].sum(axis=0).reshape(-1,4)
                        assert (test<=LIMIT+1e-8).all()
                    info = dict(seed=seed,stage=stage,scope=scope,target=target)
                    records.append(info|dict(integer=ok,relaxed=hi<=1e-8,upper=hi,lower=lo))
                    for j in range(n):
                        witnesses.append(info|dict(day=days[j],member=members[j],p_act=p[j,1],
                                                   integer_act=-1 if pick is None else pick[j]))
    table = pd.DataFrame(records)
    print(table.groupby(["scope","target","stage"])[["integer","relaxed"]].sum(),flush=True)
    if not pilot:
        flags = table.pivot(index=["seed","scope","target"],columns="stage",values="integer")
        flags["both"] = flags.fit & flags.check
        for name,data in (("bounds",table),("by_seed",flags.reset_index()),("assignments",pd.DataFrame(witnesses))):
            data.to_csv(HERE/f"{name}.csv",index=False)

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
