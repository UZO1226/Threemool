"""Evaluate the information provided by future zonal air shares in a four-step forecast."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e484"))
import lookahead

spec=importlib.util.spec_from_file_location("zone_archive_check",HERE.parent/"e449"/"verify.py")
archive=importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
PROJECT="e492_future_zone_timing"
METHODS=("held","recorded","reverse")


class Experiment:
    def __init__(self,root):
        self.root=root
        self.inlet=lookahead.Inlet(root)
        cols=[f"Q_air_{i}" for i in range(1,6)]
        frame=pd.read_csv(lookahead.RAW/"train_val_test_online_dataset.csv",sep="\t",
                          usecols=["DATETIME",*cols],parse_dates=["DATETIME"]).set_index("DATETIME")
        self.ratios=frame.div(frame.sum(axis=1),axis=0)

    def simulate(self,study,case,stage,world,dyn,banks,method,selector):
        env=study.envs[world]
        plan=None
        updated=0
        def inputs(days,t,obs,exo):
            nonlocal plan,updated
            rows=np.flatnonzero((case.code>0)&(14+6*((case.code-1)//3)==t))
            np.testing.assert_array_equal(days,case.day[rows].astype("datetime64[D]"))
            current=env.x["frac"][rows,t]
            if method=="held":
                plan=np.repeat(current[:,None],4,axis=1)
            else:
                plan=env.x["frac"][rows,t:t+4].copy()
                for slot in range(4):
                    stamp=pd.DatetimeIndex(days)+pd.Timedelta(minutes=12+15*(t+slot))
                    np.testing.assert_allclose(plan[:,slot],self.ratios.loc[stamp],atol=1e-6,rtol=0)
                if method=="reverse":
                    future=plan[:,1:].copy()
                    plan[:,1:]=future[:,::-1]
                    np.testing.assert_array_equal(plan[:,1:][:,::-1],future)
                updated+=np.any(plan[:,1:]!=current[:,None],axis=(1,2)).sum()
            return self.inlet(days,t,obs,exo)

        def project(*args):
            return lookahead.terminal.project(*args,cost_steps=4,fraction_path=plan)
        def choose(banks,eligible,query,immediate,method,projection):
            return lookahead.choose(banks,eligible,query,immediate,"one_hour",projection)
        result=lookahead.model.live(study,case,stage,world,dyn,banks,method,selector=choose,
                                    release_projection=project,forecast_input=inputs)
        if method=="held":
            with np.load(self.root/lookahead.PROJECT/study.out.name/f"{stage}_{world}_one_hour.npz") as source:
                for key,value in (("day",case.day),("member",case.member),("mask",result[0]),("trace",result[1])):
                    np.testing.assert_array_equal(source[key],value)
        else:
            assert updated>0
        return result


def report(root):
    data=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/"metrics.csv") for s in range(10,15)],ignore_index=True)
    data.to_csv(HERE/"metrics.csv",index=False)
    data[data.endpoint.isin(["day","carry"])].groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    archive.check(root,HERE,PROJECT,METHODS)
    rows=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                path=root/PROJECT/f"s{seed}"
                saved={}
                for method in METHODS:
                    with np.load(path/f"{stage}_{world}_{method}.npz") as f:
                        saved[method]=f["mask"],f["trace"]
                for first,second in (("held","recorded"),("held","reverse"),("reverse","recorded")):
                    a,b=saved[first],saved[second]
                    changed=a[0]!=b[0]
                    physical=np.any(a[1]!=b[1],axis=(1,2))
                    assert (~physical|changed).all()
                    rows.append(dict(seed=seed,stage=stage,world=world,first=first,second=second,
                                     masks=int(changed.sum()),paths=int(physical.sum())))
    pd.DataFrame(rows).to_csv(HERE/"choices.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        experiment=Experiment(a.root)
        lookahead.terminal.shrink.run(a.root,a.seed,a.smoke,build=lookahead.build,project_name=PROJECT,
                                      methods=METHODS,live=experiment.simulate)
