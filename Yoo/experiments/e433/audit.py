"""Verify executed flow and compare each ablation with the same-date paired-cost plan."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
METHODS=("paired","independent","frozen","carry")
MEASURES=("air","nh","do","mean_nh4")


def physical(trace,end):
    values=trace[:,:end]
    return np.column_stack((values[:,:,0].sum(axis=1)*.25,15*(values[:,:,1]>4).sum(axis=1),
                            15*(values[:,:,2]>2).sum(axis=1),values[:,:,1].mean(axis=1)))


def verify(root,seed):
    dest=root/"e433_matured_flow_planning"/f"s{seed}"
    expected=pd.read_csv(dest/"metrics.csv").set_index(["stage","method","world","end"])
    schedules=pd.read_csv(dest/"choices.csv").set_index(["stage","method","world","day","member"])
    metrics=[]
    hashes=[]
    for stage in ("fit","check"):
        for world in ("raw","refit"):
            with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as ref:
                neutral=np.stack([ref[k] for k in ("air","nh4","max_do")],axis=-1)
                day,member=ref["day"],ref["member"]
            masks,traces={},{}
            for name in METHODS:
                path=dest/f"{stage}_{world}_{name}.npz"
                hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  s{seed}/{path.name}")
                with np.load(path) as result:
                    for k,v in (("day",day),("member",member)):
                        np.testing.assert_array_equal(result[k],v)
                    masks[name],traces[name]=result["mask"],result["trace"]
                    chosen=schedules.loc[[(stage,name,world,d,i) for d,i in zip(day,member)]]
                    np.testing.assert_array_equal(chosen["mask"],masks[name])
                    assert (chosen.loc[~chosen.active,"mask"]==0).all()
                    assert (chosen.loc[chosen.active & (chosen.n0==0),"mask"] % 2 == 0).all()
            for end in (95,120):
                base=physical(neutral,end)
                for name in METHODS:
                    values=physical(traces[name],end)
                    delta=(values-base).mean(axis=0)
                    reference=expected.loc[(stage,name,world,end)]
                    np.testing.assert_allclose(delta,reference[list(MEASURES)].to_numpy(float),rtol=0,atol=1e-8)
                    saving=-100*delta[0]/base[:,0].mean()
                    np.testing.assert_allclose(saving,reference.saving_pct,rtol=0,atol=1e-9)
                    assert reference.half == (saving>=.5-1e-9 and (delta[1:]<=[1e-9,1e-9,.05+1e-9]).all())
                    if name=="paired":
                        continue
                    changed=masks["paired"]!=masks[name]
                    np.testing.assert_array_equal(changed,(traces["paired"]!=traces[name]).any(axis=(1,2)))
                    diff=(physical(traces["paired"],end)-values).mean(axis=0)
                    metrics.append(dict(seed=seed,stage=stage,world=world,other=name,end=end,
                                        changed_paths=changed.sum(),changed_dates=len(set(day[changed])),
                                        extra_saving_pct=-100*diff[0]/base[:,0].mean(),**dict(zip(MEASURES,diff))))
    pd.DataFrame(metrics).to_csv(dest/"paired_contrasts.csv",index=False)
    (dest/"trajectories.sha256").write_text("\n".join(hashes)+"\n")
    print(seed,"verified",len(hashes),"live trajectories",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    if args.seed is not None:
        verify(args.root,args.seed)
    else:
        files=[args.root/"e433_matured_flow_planning"/f"s{s}" for s in range(10,15)]
        pd.concat([pd.read_csv(d/"paired_contrasts.csv") for d in files]).to_csv(HERE/"paired_contrasts.csv",index=False)
        (HERE/"trajectories.sha256").write_text("".join((d/"trajectories.sha256").read_text() for d in files))
