"""Compare input sets with identical paired labels, learners, and water gates."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e384"))
import ranking


def training_authority(root,seed,dates):
    folder=root/"e385_start_authority"/f"s{seed}"
    train=[]
    for world in ranking.value.WORLDS:
        records=[]
        for d in dates:
            with np.load(folder/world/(d+".npz")) as f:
                np.testing.assert_array_equal(f["day"],[d]*5)
                np.testing.assert_array_equal(f["member"],np.arange(5))
                if f["code"][0]:
                    records.append(f["authority"])
        train.append(np.stack(records))
    train=np.stack(train)
    std=train.reshape(-1,3).std(0)
    return train,np.where(std>0,std,1.)


def inputs(root,seed,dates,tests):
    train,scale=training_authority(root,seed,dates)
    check=[]
    for world,test in zip(ranking.value.WORLDS,tests):
        with np.load(root/"e385_start_authority"/f"s{seed}"/("check_"+world+".npz")) as f:
            for expected,name in zip(test[:3],("day","member","code")):
                np.testing.assert_array_equal(expected,f[name])
            check.append(f["authority"])
    check=np.stack(check)
    return {"sensor":(True,None,None),
            "request":(True,train[...,:2]/scale[:2],check[...,:2]/scale[:2]),
            "guarded":(True,train/scale,check/scale)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    ranking.run(args.root,extra_inputs=inputs,out=HERE)
    prior=pd.read_csv(ranking.HERE/"decisions.csv").query("method=='cost_weighted'")
    sensor=pd.read_csv(HERE/"decisions.csv").query("method=='sensor'")
    cols=["seed","sample","world","day","member"]
    paired=prior.merge(sensor,on=cols,validate="one_to_one")
    assert len(paired)==len(prior)==len(sensor)
    np.testing.assert_array_equal(paired.choice_x,paired.choice_y)
    np.testing.assert_allclose(paired.regret_x,paired.regret_y,atol=1e-9,rtol=0)
