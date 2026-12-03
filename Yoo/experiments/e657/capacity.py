"""Exhaust the complete decision tables on each frozen sensor partition."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e654 import update as prior

fb, policy = prior.fb, prior.policy
EARLY, LATE = prior.FIRST,prior.LAST
CUTOFF = prior.CUT[12]
MODES = ("native","same","expanded")


def partitions(obs,later,mode):
    folder, method = ("e647","both") if mode=="native" else ("e656",mode)
    centers = pd.read_csv(HERE.parent/f"{folder}/centers.csv").query("method==@method")
    return prior.labels(obs,later,CUTOFF,[centers[centers.minute==m].groupby("cutoff") for m in (45,60)])


def scores(x,y,delta):
    rows = np.arange(len(x))
    result = []
    for a in EARLY:
        parent = a[x]
        reached = y[rows,np.minimum(parent,2)]
        arm = np.where(parent==3,6,2*parent+LATE[:,reached])
        result.append(delta[rows,arm].mean(axis=1))
    direct = np.array(result)
    sums = np.zeros_like(direct)
    for state in range(4):
        v = np.zeros((4,len(LATE),2,4))
        for p in range(3):
            for s in range(4):
                matches = (x==state)&(y[:,p]==s)
                v[p] += delta[matches,2*p:2*p+2].sum(axis=0)[LATE[:,s]]
        v[3] = delta[x==state,6].sum(axis=0)
        sums += v[EARLY[:,state]]
    np.testing.assert_allclose(sums/len(rows),direct,rtol=0,atol=1e-9)
    return direct.reshape(-1,2,4)


def rule_id(mode):
    file,filt = ("e653","width==4") if mode=="native" else ("e656","method==@mode")
    rules = pd.read_csv(HERE.parent/f"{file}/rules.csv",dtype={"early":str,"late":str})
    row, = rules.query(filt).query("cutoff==@CUTOFF").itertuples()
    return int(row.early,4)*len(LATE)+int(row.late,2)


def summarize(mode,scope,cells,records,counts):
    seeds = sorted(set(k[0] for k in cells))
    passes = []
    for seed in seeds:
        chosen = [v for (s,period,w),v in cells.items() if s==seed and scope in (period,"both")]
        vals = np.stack(chosen,axis=1)
        water = (vals[...,1:]<=policy.LIMIT[1:]+1e-9).all(axis=(1,2,3))
        saving = -vals[...,0].max(axis=(1,2))
        passed = water & (saving>=.5-1e-9)
        passes.append(passed)
        counts.append(dict(mode=mode,scope=scope,seed=seed,water_tables=water.sum(),passing_tables=passed.sum(),
                           best_saving=saving[water].max() if water.any() else None))
    all_ok = np.stack(passes,axis=1)
    n = all_ok.sum(axis=1)
    best = int(n.argmax())
    records.append(dict(mode=mode,scope=scope,common=int(n.max()),separate=int(all_ok.any(axis=0).sum()),
                        four=int((n>=4).sum()),best_rule=best,seeds="|".join(map(str,np.array(seeds)[all_ok[best]]))))


def run(root,pilot):
    data,obs,_,_ = fb.prev.load(root)
    later = fb.cluster.histories(root,data)[1]
    ref = pd.read_csv(HERE.parent/"e656/metrics.csv").query("control=='policy'").set_index(["method",*policy.KEY,"end"])
    tables,counts,individual = [],[],[]
    for mode in MODES:
        x,y = partitions(obs,later,mode)
        frozen = rule_id(mode)
        cells = {}
        for key,rows in data.frame.groupby(policy.KEY).indices.items():
            if pilot and key[0]!=11:
                continue
            d = data.delta[rows].copy()
            d[...,0] *= 100/data.neutral[rows,:,0].mean(axis=0)
            v = scores(x[rows],y[rows],d)
            cells[key] = v
            water = (v[...,1:]<=policy.LIMIT[1:]+1e-9).all(axis=(1,2))
            savings = -v[...,0].max(axis=1)
            individual.append(dict(mode=mode,**dict(zip(policy.KEY,key)),water=int(water.sum()),
                                   passing=int((water & (savings>=.5-1e-9)).sum()),
                                   best_saving=savings[water].max() if water.any() else None))
            if key[1]=="check":
                for j,end in enumerate(policy.first.ENDS):
                    rec = ref.loc[mode,*key,end]
                    np.testing.assert_allclose(v[frozen,j],[-rec.saving,rec.nh,rec.do,rec.mean_nh],atol=1e-8)
        for scope in ("fit","check","both"):
            summarize(mode,scope,cells,tables,counts)
    print(pd.DataFrame(tables).to_string(index=False))
    if not pilot:
        for name,items in (("bounds",tables),("by_seed",counts),("by_world",individual)):
            pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
