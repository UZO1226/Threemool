"""Check physical outcomes, source objectives and the timeline of every load-based choice."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from allocation import METHODS, allocate

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("physical_audit",HERE.parent/"e449"/"verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
PROJECT = "e479_load_regret"


def test_objectives():
    # All actions meet the constraints. Absolute worst saving prefers action 1,
    # scenario-relative sacrifices prefer action 0.
    savings = [[8.,5.,10.],[3.,4.,.5]]
    deltas=[]
    for values in savings:
        d=np.zeros((1,3,2,4))
        d[0,:,:,0]=-np.array(values)[:,None]
        deltas.append(d)
    neutral=np.full((1,2,4),100.)
    rules,_=allocate(np.array([0]),deltas,[neutral,neutral])
    assert [int(rules[m][0]) for m in METHODS]==[2,1,1,0]


def verify(root):
    audit.check(root,HERE,PROJECT,METHODS)
    rules=pd.read_csv(HERE/"rules.csv",keep_default_na=False)
    source=pd.read_csv(HERE.parent/"e478"/"timing.csv").set_index(["seed","stage","day"])
    checks=[]
    for seed in range(10,15):
        folder=f"s{seed}"
        for stage in ("fit","check"):
            with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_raw.npz") as tree:
                days, codes, obs=tree["day"],tree["code"],tree["sensors"][0]
            sub=rules.query("seed==@seed and stage==@stage").set_index(["day","method"])
            results={}
            for method in METHODS:
                prefix=f"{stage}_raw_{method}.npz"
                with np.load(root/PROJECT/folder/prefix) as run,np.load(
                        root/PROJECT/folder/f"{stage}_refit_{method}.npz") as other:
                    for key in ("day","member","mask"):
                        np.testing.assert_array_equal(run[key],other[key])
                    np.testing.assert_array_equal(days,run["day"])
                    ids=run["mask"]
                results[method]=ids
                for day in np.unique(days):
                    row=sub.loc[(day,method)]
                    if row.last_day:
                        assert pd.Timestamp(row.last_day)+pd.Timedelta(days=1)<pd.Timestamp(str(day))
                    same=days==day
                    pick,=np.unique(ids[same])
                    if codes[same][0]==0:
                        assert pick==0
                        continue
                    flow=float(obs[same,5][0])
                    conc=float(np.float32(source.loc[(seed,stage,day),"current"]/50.))
                    edges=np.fromstring(row.cuts,sep=" ")
                    schedule=np.fromstring(str(row.rule),sep=" ",dtype=int)
                    assert pick==schedule[np.searchsorted(edges,flow*conc,side="right")]
            for day in np.unique(days[codes>0]):
                first=np.flatnonzero(days==day)[0]
                checks.append(dict(seed=seed,stage=stage,day=day,**{m:int(results[m][first]) for m in METHODS}))
    pd.DataFrame(checks).to_csv(HERE/"decisions.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    test_objectives()
    if not args.self_test:
        verify(args.root)
