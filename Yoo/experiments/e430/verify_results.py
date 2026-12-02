"""Reproduce deployment and diagnostic physical outcomes from independently selected archived paths."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify(root):
    routes = pd.read_csv(HERE/"routes.csv")
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    for (seed,stage,world),part in routes.groupby(["seed","stage","world"]):
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            paths,day,member = f["paths"], f["day"], f["member"]
        with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as f:
            neutral = np.stack([f[key] for key in ("air","nh4","max_do")],axis=-1)
            np.testing.assert_array_equal(f["day"],day)
            np.testing.assert_array_equal(f["member"],member)
        for method,choices in part.groupby("method"):
            np.testing.assert_array_equal(choices.day,day)
            np.testing.assert_array_equal(choices.member,member)
            trace = paths[choices["mask"].to_numpy(int), np.arange(len(day))]
            if method == "predicted":
                with np.load(root/"e429_delivered_history"/f"s{seed}"/f"{stage}_{world}_updated.npz") as f:
                    np.testing.assert_array_equal(trace,f["trace"])
                    np.testing.assert_array_equal(choices["mask"],f["mask"])
            for end in (95,120):
                actual,ref = trace[:,:end],neutral[:,:end]
                volume = (actual[...,0]-ref[...,0]).sum(axis=1).mean()*.25
                nh = np.sum((actual[...,1]>4).astype(int)-(ref[...,1]>4),axis=1).mean()*15
                do = np.sum((actual[...,2]>2).astype(int)-(ref[...,2]>2),axis=1).mean()*15
                mean = (actual[...,1]-ref[...,1]).mean()
                saving = -100*volume/(ref[...,0].sum(axis=1).mean()*.25)
                row = metrics.loc[(seed,stage,world,method,end)]
                np.testing.assert_allclose([saving,volume,nh,do,mean],
                                           row[["saving_pct","air","nh","do","mean_nh4"]].to_numpy(float),atol=1e-8,rtol=0)
                assert row.half == (saving >= .5 and nh<=0 and do<=0 and mean<=.05+1e-9)
    print("verified 20 deployed trajectories and 200 diagnostic endpoints",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
