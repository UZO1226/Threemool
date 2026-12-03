"""Rebuild the prior-load and current-NH4 partitions from the stored paired paths."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("trace_audit",HERE.parent/"e449"/"verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
METHODS = ("load","nh","joint","quartile")


def run(root):
    project = "e482_load_response_control"
    audit.check(root,HERE,project,METHODS)
    timing = pd.read_csv(HERE.parent/"e478"/"timing.csv").set_index(["seed","stage","day"])
    rules = pd.read_csv(HERE/"rules.csv",keep_default_na=False).set_index(["seed","stage","day","method"])
    rows, comparisons = [], []
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                prefix = f"{stage}_{world}"
                with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{prefix}.npz") as tree:
                    day, member, code = tree["day"], tree["member"], tree["code"]
                    flow, path = tree["sensors"][0,:,5], tree["paths"][0]
                saved, traces = {}, {}
                for method in METHODS:
                    with np.load(root/project/f"s{seed}"/f"{prefix}_{method}.npz") as out:
                        np.testing.assert_array_equal(day,out["day"])
                        np.testing.assert_array_equal(member,out["member"])
                        saved[method] = out["mask"]
                        traces[method] = out["trace"]
                        assert (out["mask"][code==0]==0).all()
                for comparison in ("load","nh","quartile"):
                    requested = saved["joint"] != saved[comparison]
                    realized = (traces["joint"] != traces[comparison]).any(axis=(1,2))
                    assert (~realized | requested).all() and (~requested | (code>0)).all()
                    comparisons.append(dict(seed=seed,stage=stage,world=world,comparison=comparison,
                                            active=int((code>0).sum()),commands=int(requested.sum()),paths=int(realized.sum())))
                for i in np.flatnonzero(code>0):
                    source = timing.loc[(seed,stage,day[i])]
                    step = int(source.step)
                    assert step == 14+6*((code[i]-1)//3)
                    load = float(flow[i])*float(np.float32(source.current/50.))
                    increased = int(np.float32(path[i,step-1,1]) > np.float32(path[i,step-3,1]))
                    masks = {}
                    for method in METHODS:
                        row = rules.loc[(seed,stage,day[i],method)]
                        if row.last_day:
                            assert pd.Timestamp(row.last_day)+pd.Timedelta(days=1)<pd.Timestamp(str(day[i]))
                        cuts = np.fromstring(row.edges,sep=" ")
                        group = np.searchsorted(cuts,load,side="right")
                        if method=="nh":
                            group = increased
                        elif method=="joint":
                            group = 2*group+increased
                        options = np.fromstring(str(row.rule),dtype=int,sep=" ")
                        masks[method] = saved[method][i]
                        assert masks[method]==options[group]
                    rows.append(dict(seed=seed,stage=stage,world=world,day=day[i],member=member[i],
                                     inlet_load=load,nh_increased=increased,**masks))
    pd.DataFrame(rows).to_csv(HERE/"decisions.csv",index=False)
    pd.DataFrame(comparisons).to_csv(HERE/"comparisons.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
