"""Bound the value of retaining response magnitude and sharing decisions across periods."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e397"))
import observed

capacity = observed.capacity
NAMES = observed.NAMES
MENU = observed.MENUS["stop_both"]
IDS = np.array([NAMES.index(a) for a in MENU])
SCHEMES = ("sign", "zero", "magnitude")


def boundaries(root,seed):
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as archive:
        days = archive["training_days"][:-1]
    assert len(days)==83
    samples = []
    for world,day in product(("raw","refit"),days):
        with np.load(root/"e393_probe_costs"/f"s{seed}"/world/(day+".npz")) as sample:
            np.testing.assert_array_equal(sample["day"],[day]*5)
            samples.append(sample["response"][sample["code"]>0,1:])
    changes = np.concatenate(samples)
    edges = np.full((2,2), np.inf)
    counts = np.zeros((2,2), int)
    for column,sign_id in product(range(2),repeat=2):
        x = changes[:,column]*(2*sign_id-1)
        tail = x[x>0]
        counts[column,sign_id] = len(tail)
        if len(tail):
            edges[column,sign_id] = np.median(tail)
    return edges,counts


def encode(change,delivered,edges):
    sign = (change>0).astype(int)
    zero = np.sign(change).astype(int)+1
    mag = np.where(change<0,1-(np.abs(change)>edges[:,0]).astype(int),
                   np.where(change>0,3+(change>edges[:,1]).astype(int),2))
    return {name:levels[:,0]+k*levels[:,1]+k*k*delivered
            for name,levels,k in (("sign",sign,2),("zero",zero,3),("magnitude",mag,5))}


def read(root,seed,stage,world,edges):
    active,z,cost,paths,neutral = observed.read(root,seed,stage,world)
    with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as f:
        code = f["code"]
    rows = np.flatnonzero(active)
    t = 6*((code[rows]-1)//3)+12
    def sensors(step):
        return paths[0,rows,step,1:].astype(np.float32).astype(float)
    change = np.zeros((len(z),2))
    change[rows] = sensors(t)-sensors(t-1)
    labels = encode(change, (z//4)%2, edges)
    np.testing.assert_array_equal(labels["sign"][active], z[active]%8)
    return active,labels,cost[:,IDS],paths,neutral


def solve(data,scheme):
    keys = np.unique(np.concatenate([labels[scheme][active] for active,labels,*_ in data.values()]))
    group = []
    for active,labels,cost,_,_ in data.values():
        group.append(np.stack([cost[active&(labels[scheme]==k)].sum(axis=0) for k in keys]))
    _,score,pick = capacity.optimize(np.concatenate(group,axis=2))
    if pick is None:
        return score,keys,None,[]
    mapping = np.full(keys.max()+1,NAMES.index("cut"))
    mapping[keys] = IDS[pick]
    checks = []
    for (stage,world),(active,labels,_,paths,neutral) in data.items():
        acts = np.zeros(len(active),int)
        acts[active] = mapping[labels[scheme][active]]
        trace = paths[acts,np.arange(len(active))]
        for end in capacity.ENDS:
            base = capacity.report.physical(neutral,end).mean(0)
            d = capacity.report.physical(trace,end).mean(0)-base
            assert (d[1:]<=capacity.LIMIT[1:]+1e-8).all()
            checks.append(dict(stage=stage,world=world,end=end,saving_pct=-100*d[0]/base[0],
                               **dict(zip(capacity.report.MEASURES,d))))
    np.testing.assert_allclose(score,min(v["saving_pct"] for v in checks),atol=1e-7,rtol=0)
    return score,keys,mapping[keys],checks


def run(root):
    bounds,rules,metrics,edges_used = [],[],[],[]
    old = pd.read_csv(observed.HERE/"bounds.csv").query(
        "menu=='stop_both' and scheme=='delivery_response'").set_index("seed")
    for seed in range(10,15):
        edges,counts = boundaries(root,seed)
        edges_used.extend(dict(seed=seed,sensor=name,direction=direction,median_abs=edges[i,j],
                               observations=counts[i,j]) for i,name in enumerate(("NH4","max_DO"))
                          for j,direction in enumerate(("decrease","increase")))
        data = {(stage,world):read(root,seed,stage,world,edges)
                for stage,world in product(("fit","check"),("raw","refit"))}
        for scheme,scope in product(SCHEMES,("fit","check","common")):
            cases = {k:v for k,v in data.items() if scope=="common" or k[0]==scope}
            score,keys,pick,checks = solve(cases,scheme)
            key = dict(seed=seed,scheme=scheme,scope=scope)
            if scheme=="sign" and scope=="common":
                np.testing.assert_allclose(np.nan if score is None else score,old.loc[seed,"worst_pct"],
                                           atol=1e-7,rtol=0,equal_nan=True)
            bounds.append(dict(**key,occupied=len(keys),worst_pct=score,feasible=score is not None,
                               half=score is not None and score>=.5-1e-8))
            if pick is not None:
                rules.extend(dict(**key,cell=k,choice=NAMES[a]) for k,a in zip(keys,pick))
                metrics.extend(dict(**key,**row) for row in checks)
        print(seed,"verified",flush=True)
    df = pd.DataFrame(bounds)
    for _,g in df.groupby(["seed","scope"]):
        ordered = g.set_index("scheme").worst_pct.reindex(SCHEMES).fillna(-1e10)
        assert (np.diff(ordered)>=-1e-7).all()
    for _,g in df.groupby(["seed","scheme"]):
        values = g.set_index("scope").worst_pct.fillna(-1e10)
        assert values["common"]<=min(values["fit"],values["check"])+1e-7
    for name,t in (("bounds",df),("rules",rules),("metrics",metrics),("edges",edges_used)):
        pd.DataFrame(t).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
