"""Predict the paired effects of maintaining corrections or returning at 45 minutes."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e571 import select_program as past
from e572 import grouped

METHODS = ("all", "clock", "count")
TARGETS = ("air", "nh", "do", "mean_nh")
PROJECT = "e576_clock_transfer"


def nearby(hist, date, blocked, query, ctx, step):
    rows = hist.rows[(hist.day+1 < date) & ~np.isin(hist.day,blocked)]
    features = hist.x[ctx[1]%2][:,[1,4]].copy()
    features[:,0] = 2-features[:,0]
    if not len(rows):
        return {k: rows for k in METHODS}
    scale = features[rows].std(0)
    scale[scale<1e-8] = 1.
    dist = np.square((features[rows]-query)/scale).sum(1)
    ordered = rows[np.lexsort((hist.member[rows],hist.day[rows],dist))]
    def distinct(indices):
        _, first = np.unique(hist.day[indices],return_index=True)
        return indices[np.sort(first)[:5]]
    unrestricted = distinct(ordered)
    same = distinct(ordered[hist.step[ordered]==step])
    return dict(all=unrestricted, clock=same, count=unrestricted[:len(same)])


def run(root, seed, pilot):
    archives = [past.Archive(root,seed,w) for w in past.dose.pi.WORLDS]
    data, sources = [], []
    for stage in ("fit","check"):
        for world in past.dose.pi.WORLDS:
            info = past.dose.program(root,f"s{seed}",stage,world)
            day,member,code,_,state,_,baseline = info
            days = day.astype("datetime64[D]")
            blocked = np.unique(np.r_[days-1,days,days+1])
            rows = np.flatnonzero(state["neighbors"]>0)
            step = 15+6*((code[rows]-1)//3)
            feat = past.features(baseline[rows],step)[:,[1,4]]
            feat[:,0] = 2-feat[:,0]
            _,_,menu,paths,_,_ = grouped.load_run(root,seed,stage,world)
            rr = np.arange(len(day))
            take, release = (paths[menu[i],rr] for i in (13,18))
            actual = past.physical(release)-past.physical(take)
            np.testing.assert_array_equal(past.features(take[rows],step),past.features(release[rows],step))
            for r,x,t in zip(rows,feat,step):
                ctx = tuple(int(state[k][r]) for k in ("parent","at45","rule60","rule75"))
                ctx = (ctx[0],ctx[1]%4,ctx[2],ctx[3])
                forecasts = {m:[] for m in METHODS}
                counts = []
                for hist,source in zip(archives,past.dose.pi.WORLDS):
                    choices = nearby(hist,days[r],blocked,x,ctx,t)
                    cost = hist.costs(ctx)
                    counts.append(len(choices["clock"]))
                    for name,ids in choices.items():
                        assert (hist.day[ids]+1<days[r]).all() and not np.isin(hist.day[ids],blocked).any()
                        assert len(set(hist.day[ids])) == len(ids)
                        if name=="clock":
                            assert (hist.step[ids]==t).all()
                        forecasts[name].append((cost[18,ids]-cost[13,ids]).mean(0) if len(ids) else np.zeros((2,4)))
                        for j in ids:
                            sources.append(dict(seed=seed,stage=stage,world=world,day=day[r],member=member[r],
                                                method=name,source_world=source,source_day=hist.day[j],source_member=hist.member[j],
                                                step=t,source_step=hist.step[j]))
                for end_i,end in enumerate((95,120)):
                    base=dict(seed=seed,stage=stage,world=world,day=day[r],member=member[r],end=end,step=t,
                              clock_days=min(counts),do_margin=x[0],volume45=x[1])
                    for name,est in forecasts.items():
                        avg = np.mean(est,axis=0)[end_i]
                        data.append(dict(**base,method=name,**dict(zip(TARGETS,actual[r,end_i])),
                                         **dict(zip(("pred_"+k for k in TARGETS),avg))))
            print(seed,stage,world,"paired histories checked",flush=True)
            if pilot:
                focus=[v for v in data if v["day"]=="2021-07-15" and v["member"]==4]
                assert focus
            if pilot and world=="refit":
                test = pd.DataFrame(data).query("day=='2021-07-15' and member==4 and world=='refit'")
                np.testing.assert_array_equal(test["do"],-30.)
                return
    dst=root/PROJECT/f"s{seed}"
    dst.mkdir(parents=True,exist_ok=True)
    for name,records in (("effects",data),("donors",sources)):
        pd.DataFrame(records).to_csv(dst/f"{name}.csv",index=False)


def collect(root):
    frames = [pd.read_csv(root/PROJECT/f"s{s}"/"effects.csv") for s in range(10,15)]
    results=pd.concat(frames,ignore_index=True)
    results.to_csv(HERE/"effects.csv",index=False)
    summary=[]
    for (stage,method,end),g in results.groupby(["stage","method","end"]):
        for subset, part in (("all",g),("clock_supported",g[g.clock_days>0])):
            actual,estimate=part["do"].to_numpy(),part.pred_do.to_numpy()
            nonzero=actual!=0
            summary.append(dict(stage=stage,method=method,end=end,subset=subset,n=len(part),nonzero=nonzero.sum(),
                                hits=(np.sign(actual[nonzero])==np.sign(estimate[nonzero])).sum(),
                                false_alarm=(estimate[~nonzero]!=0).sum(),
                                mae=abs(actual-estimate).mean(),zero_mae=abs(actual).mean()))
    pd.DataFrame(summary).to_csv(HERE/"summary.csv",index=False)


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("root",type=Path)
    arg.add_argument("--seed",type=int,choices=range(10,15))
    arg.add_argument("--pilot",action="store_true")
    args=arg.parse_args()
    if args.seed is None:
        collect(args.root)
    else:
        run(args.root,args.seed,args.pilot)
