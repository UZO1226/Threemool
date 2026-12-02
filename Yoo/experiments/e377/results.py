"""Compare the four matched directional interventions at both endpoints."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e363"))
from report import read_cell, physical, MEASURES


def run(root):
    metrics, contrasts = [], []
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell = Path(f"s{seed}")/stage/world
                days,members,traces = read_cell(root,cell)
                arms = {"off":traces["neutral"]}
                for arm in ("both","cut","raise"):
                    project,file = ("e369_timed_recovery","timed") if arm=="both" else ("e377_directional_trial",arm)
                    with np.load(root/project/cell/(file+".npz")) as f:
                        np.testing.assert_array_equal(f["day"],days)
                        np.testing.assert_array_equal(f["member"],members)
                        arms[arm]=f["trace"]
                for end in (95,120):
                    key=dict(seed=seed,stage=stage,world=world,end=end)
                    costs={arm:physical(tr,end) for arm,tr in arms.items()}
                    for arm,cost in costs.items():
                        diff=(cost-costs["off"]).mean(axis=0)
                        pct=-100*diff[0]/costs["off"][:,0].mean()
                        safe=(diff[1:]<=[0,0,.05]).all()
                        metrics.append(dict(**key,arm=arm,**dict(zip(MEASURES,diff)),saving_pct=pct,
                                            safe=safe,half=safe and pct>=.5))
                    cut_alone=costs["cut"]-costs["off"]
                    raise_alone=costs["raise"]-costs["off"]
                    add_cut=costs["both"]-costs["raise"]
                    add_raise=costs["both"]-costs["cut"]
                    interaction=add_cut-cut_alone
                    np.testing.assert_allclose(interaction,add_raise-raise_alone,atol=1e-8,rtol=0)
                    for effect,delta in (("cut_alone",cut_alone),("raise_alone",raise_alone),("cut_with_raise",add_cut),
                                         ("raise_with_cut",add_raise),("interaction",interaction)):
                        contrasts.append(dict(**key,effect=effect,**dict(zip(MEASURES,delta.mean(0)))))
    table=pd.DataFrame(metrics)
    old=pd.read_csv(HERE.parent/"e375/metrics.csv").query("arm=='timed'").drop(columns="arm")
    paired=table.query("arm=='both'").merge(old,on=["seed","stage","world","end"],validate="one_to_one")
    assert len(paired)==40
    for k in (*MEASURES,"saving_pct","half"):
        np.testing.assert_allclose(paired[k+"_x"],paired[k+"_y"],atol=1e-8,rtol=0)
    table.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(contrasts).to_csv(HERE/"contrasts.csv",index=False)
    table.groupby(["seed","stage","arm"]).half.all().to_csv(HERE/"by_seed.csv")
    print(table.groupby(["arm","end"]).half.sum())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
