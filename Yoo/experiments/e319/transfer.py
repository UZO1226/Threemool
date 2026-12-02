"""Separate the best common routing rule from the value of transferring a source-period rule."""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/"e318"))
from first_proposal import event_data
from router import quality
sys.path.insert(0,str(EXP/"e305"))
from profile_space import HistoricalStudy, WORLDS, by_date, read_tables, replay_optimum, save_complete
from trigger_response import LIMIT

PROJECT = "e319_portfolio_transfer"
MODES = ("opening","proposals","fresh")
STAGES = ("fit","check")


@dataclass(frozen=True)
class Split:
    column: int
    cut: float
    left: int
    right: int

    def apply(self, data):
        side = True if self.column < 0 else data["x"][:, self.column] <= self.cut
        return data["codes"][np.arange(len(data["x"])),np.where(side,self.left,self.right)]


def cuts(training):
    yield -1, 0.
    x = np.concatenate([d["x"][d["active"]] for d in training])
    for column in range(x.shape[1]):
        v = np.unique(x[:,column])
        for cut in v[:-1] + (v[1:]-v[:-1])/2:
            yield column, float(cut)


def outcomes(data, ids):
    n = len(data["x"])
    sums = data["cost"][:, np.arange(n), ids].sum(axis=-2)
    pct = 100*sums[...,0]/data["volume"].sum(axis=1).reshape((2,)+(1,)*(ids.ndim-1))
    return pct, sums[...,1:]/n


def optimize(training):
    pairs = np.array(list(product(range(4), repeat=2)))
    best, winner = -np.inf, None
    for col, cut in cuts(training):
        use = pairs[pairs[:,0]==pairs[:,1]] if col<0 else pairs
        scores = []
        for d in training:
            low = True if col<0 else d["x"][:,col]<=cut
            selected = np.where(low,use[:,:1],use[:,1:])
            ids = d["codes"][np.arange(len(d["x"])),selected]
            pct, water = outcomes(d,ids)
            scores.append(np.where((water<=LIMIT).all(axis=(0,-1)),pct.min(axis=0),-np.inf))
        gains = np.min(scores,axis=0)
        k = int(gains.argmax())
        if gains[k] > best + 1e-12:
            winner, best = Split(col,cut,*map(int,use[k])),gains[k]
    assert winner is not None and best >= 0
    return winner, best


def load(root, seed, stage):
    tables = read_tables(root,seed,stage,False)
    data = by_date(tables)
    cell = root/"e315_opening_quality"/f"s{seed}"/stage
    actions = []
    for w in WORLDS:
        arm = {}
        for name in ("quality","swapped","pooled"):
            with np.load(cell/w/(name+".npz")) as trace:
                arm[name]=trace["code"][::5]
                np.testing.assert_array_equal(trace["day"],np.repeat(data["day"],5))
                np.testing.assert_array_equal(trace["code"],np.repeat(arm[name],5))
                observed = trace["readings"]
                if actions or name != "quality":
                    np.testing.assert_array_equal(observed, windows)
                else:
                    windows = observed
        high = quality(windows[:,0])
        lo = np.where(high,arm["swapped"],arm["quality"])
        hi = np.where(high,arm["quality"],arm["swapped"])
        actions.append(np.column_stack([np.zeros(len(lo),int),arm["pooled"],lo,hi]))
    np.testing.assert_array_equal(*actions)
    return tables, data, actions[0], windows


def probe():
    def sample(feature, gain):
        f=np.array(feature,dtype=float)[:,None]
        n=len(f)
        cost=np.zeros((2,n,22,4))
        cost[:,:,1,0]=gain
        return dict(x=f, active=np.ones(n,bool), codes=np.tile([0,1,0,0],(n,1)),
                    cost=cost, volume=np.full((2,n),100.))
    a = sample([0,0,2,2],[2,2,-4,-4])
    b = sample([0,0,2,2],[-4,-4,2,2])
    winner,score=optimize([a])
    assert winner.cut==1 and score==1
    assert min(outcomes(b,winner.apply(b))[0])<0 and optimize([a,b])[1]==0
    a["cost"][0,:,1,1]=[2,2,-1,-1]
    truth=0.
    for t,l,r in product([-1,1,3],range(4),range(4)):
        ids=[codes[l if x[0]<=t else r] for x,codes in zip(a["x"],a["codes"],strict=True)]
        effects=np.array([np.mean([world[i,k] for i,k in enumerate(ids)],axis=0) for world in a["cost"]])
        if (effects[:,1:]<=LIMIT).all():
            truth=max(truth,min(effects[:,0]))
    np.testing.assert_allclose(optimize([a])[1],truth)


def run(root, seed):
    inputs = [load(root,seed,st) for st in STAGES]
    study=HistoricalStudy(seed,root/PROJECT)
    upper=pd.read_csv(root/"e317_portfolio"/"bound.csv").query("seed==@seed").set_index("stage")
    rows, witnesses = [], []
    for mode in MODES:
        training=[]
        for stage,(_,data,ids,windows) in zip(STAGES,inputs,strict=True):
            np.testing.assert_array_equal(data["day"],study.dates[stage])
            event,x=event_data(ids,windows,mode)
            training.append(dict(data,codes=ids,x=x.astype(float),active=np.ones(len(ids),bool) if mode=="opening" else event<7))
        joint,max_joint=optimize(training)
        singles=[optimize([d]) for d in training]
        assert max_joint<=min(v for _,v in singles)+1e-9
        if mode!="opening":
            assert old_joint<=max_joint+1e-9
        old_joint=max_joint
        for source,rule in (("shared",joint),("fit",singles[0][0]),("check",singles[1][0])):
            for i,(stage,d) in enumerate(zip(STAGES,training,strict=True)):
                ids=rule.apply(d)
                pct,water=outcomes(d,ids)
                feasible=bool((water<=LIMIT).all())
                assert singles[i][1] <= min(upper.loc[stage,["raw_pct","refit_pct"]])+1e-7
                if source in (stage,"shared"):
                    assert feasible
                rows.append(dict(seed=seed,mode=mode,source=source,target=stage,**vars(rule),
                                 raw_pct=pct[0],refit_pct=pct[1],raw_nh=water[0,0],raw_do=water[0,1],
                                 raw_mean=water[0,2],refit_nh=water[1,0],refit_do=water[1,1],refit_mean=water[1,2],
                                 feasible=feasible,positive=feasible and min(pct)>0,half=feasible and min(pct)>=.5))
                if mode=="fresh":
                    replay_optimum(study,root,seed,stage,source,inputs[i][0],ids,pct,water)
                    witnesses.extend(dict(seed=seed,source=source,target=stage,day=day,code=code)
                                     for day,code in zip(d["day"],ids,strict=True))
    save_complete(pd.DataFrame(rows),study.out/"transfer.csv")
    save_complete(pd.DataFrame(witnesses),study.out/"witness.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    probe()
    if args.seed is not None:
        run(args.root,args.seed)
    else:
        out=args.root/PROJECT
        for name in ("transfer","witness"):
            frame=pd.concat([pd.read_csv(out/f"s{s}"/(name+".csv")) for s in range(10,15)],ignore_index=True)
            save_complete(frame,out/(name+".csv"))
        d=pd.read_csv(out/"transfer.csv")
        assert len(d)==90 and not d.duplicated(["seed","mode","source","target"]).any()
        flags=d.groupby(["mode","source","seed"])[["positive","half"]].all().groupby(["mode","source"]).sum()
        save_complete(flags.reset_index(),out/"verdict.csv")
        print(flags.to_string())
