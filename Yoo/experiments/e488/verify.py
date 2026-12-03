"""Reintegrate all late corrections and verify the nested one- and four-cut policies."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def costs(x,end):
    a,n,o=x[:,:end].transpose(2,0,1)
    return np.array([a.sum()*.25,15*(n>4).sum(),15*(o>2).sum(),n.sum()/end])/len(a)


def verify(root):
    summary=pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","endpoint"])
    comparisons=[]
    for seed in range(10,15):
        folder=f"s{seed}"
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                name=f"{stage}_{world}"
                with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as off:
                    neutral=np.stack([off[k] for k in ("air","nh4","max_do")],axis=-1)
                with np.load(root/"e484_guarded_three_hour_cost"/folder/f"{name}_three_hours.npz") as source:
                    parent=source["trace"]
                variants={}
                for method in ("original","high_one","high_four","ready_four"):
                    with np.load(root/"e488_late_air_feedback"/folder/f"{name}_{method}.npz") as f:
                        trace,flags=f["trace"],f["selected"]
                        variants[method]=(trace,flags)
                        begin=np.where(f["code"]>0,26+6*((f["code"]-1)//3),121)
                        post=np.arange(120)>=begin[:,None]
                        np.testing.assert_array_equal(trace[~post],parent[~post])
                        assert not flags[:,95:].any() and not flags[~post].any()
                        driver=f["audit"][:,:,0]
                        local=np.where(flags,trace[:,:,0]-driver,0.)
                        remaining=np.where(post,driver-parent[:,:,0],0.)
                        np.testing.assert_allclose(local+remaining,trace[:,:,0]-parent[:,:,0],rtol=0,atol=1e-8)
                    for end,endpoint in ((95,"day"),(120,"carry")):
                        base=costs(neutral,end)
                        d=costs(trace,end)-base
                        ref=summary.loc[(seed,stage,world,method,endpoint)]
                        np.testing.assert_allclose([*d,-100*d[0]/base[0]],ref[
                            ["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),rtol=0,atol=1e-8)
                one,one_flags=variants["high_one"]
                four,many_flags=variants["high_four"]
                n=many_flags.sum(1)
                for i in range(len(one)):
                    events=np.flatnonzero(many_flags[i])
                    np.testing.assert_array_equal(np.flatnonzero(one_flags[i]),events[:1])
                    end=events[1] if len(events)>1 else 120
                    np.testing.assert_array_equal(one[i,:end],four[i,:end])
                    if end<120:
                        assert one[i,end,0]>four[i,end,0]
                comparisons.append(dict(seed=seed,stage=stage,world=world,eligible_paths=int((n>0).sum()),
                                        multiple_paths=int((n>1).sum()),all_four=int((n==4).sum())))
    pd.DataFrame(comparisons).to_csv(HERE/"nested.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
