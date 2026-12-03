"""Compare observed assignments against every paired within-date reassignment."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e442"))
import matched
stable=matched.stable
PROJECT="e485_load_response_targeting"
METHODS=("load","nh","joint")


def run(root,seed):
    src=root/"e482_load_response_control"/f"s{seed}"
    prior=pd.read_csv(src/"metrics.csv").set_index(["stage","world","method","endpoint"])
    dates,metrics=[],[]
    for stage in stable.STAGES:
        cells=[stable.load(root,seed,stage,w) for w in stable.WORLDS]
        signatures=[matched.signatures(root,seed,stage,w) for w in stable.WORLDS]
        day=cells[0].day
        for method in METHODS:
            assignments=[]
            for w in stable.WORLDS:
                with np.load(src/f"{stage}_{w}_{method}.npz") as saved:
                    np.testing.assert_array_equal(saved["day"],day)
                    np.testing.assert_array_equal(saved["member"],cells[0].member)
                    codes=np.searchsorted(stable.MASKS,saved["mask"])
                    np.testing.assert_array_equal(stable.MASKS[codes],saved["mask"])
                    assignments.append(codes)
            totals=np.zeros((3,2,4,4))
            for d in np.unique(day):
                rows=np.flatnonzero(day==d)
                np.testing.assert_array_equal(cells[0].member[rows],np.arange(5))
                effects, labels, choices=[],[],[]
                same_counts=np.ones(len(matched.PERM),bool)
                for w,(flags,ids) in enumerate(signatures):
                    actual=assignments[w][rows]
                    shuffled=actual[matched.PERM]
                    counts=flags[rows,shuffled].sum(1)
                    same_counts &= (counts==counts[0]).all(1)
                    effects.append(cells[w].delta[rows,shuffled])
                    labels.append(ids[rows,shuffled])
                    choices.append(shuffled)
                assert same_counts[0] and np.array_equal(matched.PERM[0],np.arange(5))
                for k,keep in enumerate((np.ones(len(same_counts),bool),same_counts),1):
                    n=keep.sum()
                    distinct=len(np.unique(np.column_stack(labels)[keep],axis=0))
                    dates.append(dict(seed=seed,stage=stage,method=method,day=d,
                                      control=("commands","delivered")[k-1],permutations=n,distinct=distinct))
                    if method=="load":
                        assert distinct==1
                    for w in range(2):
                        sampled=effects[w][keep]
                        freq=np.stack([(choices[w][keep]==i).mean(0) for i in range(len(stable.MASKS))],axis=1)
                        avg=np.einsum("rm,rmhc->rhc",freq,cells[w].delta[rows])
                        np.testing.assert_allclose(avg,sampled.mean(0),rtol=0,atol=1e-8)
                        if distinct==1:
                            np.testing.assert_allclose(avg,effects[w][0],rtol=0,atol=1e-8)
                        totals[k,w]+=avg.sum(0)/len(day)
                        if k==1:
                            totals[0,w]+=effects[w][0].sum(0)/len(day)
            for k,control in enumerate(("actual","commands","delivered")):
                for w,world in enumerate(stable.WORLDS):
                    for h,endpoint in enumerate(stable.CONDITIONS):
                        delta=totals[k,w,h]
                        pct=-100*delta[0]/cells[w].air_base[h]
                        safe=(delta[1:]<=stable.LIMIT[1:]+1e-9).all()
                        half=safe and pct>=.5-1e-9
                        if k==0:
                            ref=prior.loc[stage,world,method,endpoint]
                            np.testing.assert_allclose([*delta,pct],ref[[*matched.NAMES,"saving_pct"]].to_numpy(float),atol=1e-8,rtol=0)
                            assert ref.half==half
                        metrics.append(dict(seed=seed,stage=stage,method=method,control=control,world=world,
                                            endpoint=endpoint,saving_pct=pct,safe=safe,half=half,**dict(zip(matched.NAMES,delta))))
    out=root/PROJECT/f"s{seed}"
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(dates).to_csv(out/"dates.csv",index=False)
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    print(seed,"all identity and expectation checks passed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("dates","metrics"):
            t=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            t.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                t.query("endpoint in ['day','carry']").groupby(["seed","method","control","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
