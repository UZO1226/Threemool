"""Match physical switch counts and directions for the last 15-minute command."""
import argparse
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e472"))
import information as info

PROJECT = "e531_final_switch_allocation"
PERMS = np.array(list(permutations(range(5))))
COUNTS = np.array([m.bit_count() for m in range(16)])


def prepare(root, folder, stage, world, method, log, case):
    day, member, code, _, _, paths, _ = case
    active = np.flatnonzero(code)
    with np.load(root/"e530_observed_last_command"/folder/f"{stage}_{world}_{method}.npz") as f:
        chosen = f["mask"]
        np.testing.assert_array_equal(paths[chosen,np.arange(len(day))],f["trace"])
    d = log.query("stage==@stage and world==@world and method==@method").set_index(["day","member"])
    d = d.loc[list(zip(day[active],member[active]))]
    plan, parent = chosen.copy(), chosen.copy()
    plan[active], parent[active] = d.at60, d.parent
    allowed = np.zeros(len(day),bool)
    allowed[active] = d.neighbors > 0
    if method=="one":
        with np.load(root/"e530_observed_last_command"/folder/f"{stage}_{world}_baseline.npz") as f:
            allowed &= (plan%8==f["mask"]%8)
    alternate = plan ^ 8
    allowed &= (COUNTS[alternate]<=3) & (COUNTS[alternate^parent]<=2)
    step=np.where(code>0,17+6*((code-1)//3),0)
    r=np.arange(len(day))
    current=paths[plan,r,step,0]
    alternative_trace=paths[np.where(allowed,alternate,plan),r]
    sign=np.sign(alternative_trace[r,step,0]-current).astype(int)
    switched = chosen!=plan
    assert (~switched | allowed).all()
    same = sign==0
    np.testing.assert_array_equal(alternative_trace[same], paths[plan[same],r[same]])
    allowed &= sign!=0
    assert (chosen[switched]==alternate[switched]).all()
    physical = switched & (sign!=0)
    np.testing.assert_array_equal(paths[np.where(physical,alternate,plan),r],paths[chosen,r])
    return plan, allowed, sign, physical


def run(root,seed):
    folder=f"s{seed}"
    src=root/"e530_observed_last_command"/folder
    log=pd.read_csv(src/"decisions.csv")
    old=pd.read_csv(src/"metrics.csv")
    summary, diversity=[],[]
    for stage in ("fit","check"):
        worlds=("raw","refit")
        cases=[info.read(root,seed,stage,w,masks=np.arange(16)) for w in worlds]
        for c in cases[1:]:
            for a,b in zip(cases[0][:3],c[:3]):
                np.testing.assert_array_equal(a,b)
        day,member=cases[0][:2]
        for method in ("baseline","flow","water","one","both"):
            states=[prepare(root,folder,stage,w,method,log,c) for w,c in zip(worlds,cases)]
            totals=np.zeros((3,2,2,4))
            for date in np.unique(day):
                r=np.flatnonzero(day==date)
                np.testing.assert_array_equal(member[r],np.arange(5))
                valid=np.ones(len(PERMS),bool)
                masks,labels=[],[]
                for plan, allowed, sign, switched in states:
                    flips=switched[r][PERMS]
                    valid &= (~flips | allowed[r]).all(1)
                    for direction in (-1,1):
                        counts=(flips & (sign[r]==direction)).sum(1)
                        valid &= counts==counts[0]
                    labels.append(flips)
                    masks.append(np.where(flips,plan[r]^8,plan[r]))
                assert valid[0]
                _, multiplicity=np.unique(np.column_stack(labels)[valid],axis=0,return_counts=True)
                assert np.ptp(multiplicity)==0
                diversity.append(dict(seed=seed,stage=stage,method=method,day=date,
                                      permutations=int(valid.sum()),distinct=len(multiplicity)))
                for w,c in enumerate(cases):
                    assigned=masks[w][valid]
                    scores=c[4][r,assigned].sum(1)
                    plan=states[w][0][r]
                    totals[:,w]+=np.stack((scores[0],c[4][r,plan].sum(0),scores.mean(0)))
            for j,control in enumerate(("actual","hold60","matched")):
                for w,world in enumerate(worlds):
                    for e,end in enumerate((95,120)):
                        cost=totals[j,w,e]
                        air,nh,do,mean_nh=cost
                        if control=="actual":
                            ref=old.query("stage==@stage and method==@method and world==@world and end==@end").iloc[0]
                            np.testing.assert_allclose(cost,[-ref.saving_pct,ref.nh,ref["do"],ref.mean_nh],atol=1e-8,rtol=0)
                        summary.append(dict(seed=seed,stage=stage,method=method,control=control,world=world,
                                            end=end,saving_pct=-air,nh=nh,do=do,mean_nh=mean_nh,
                                            half=(cost<=info.LIMIT+1e-9).all()))
    out=root/PROJECT/folder
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summary).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(diversity).to_csv(out/"allocations.csv",index=False)
    print(seed,"all daily allocations and actual operating costs verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("metrics","allocations"):
            df=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            df.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                df.groupby(["seed","method","control","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
