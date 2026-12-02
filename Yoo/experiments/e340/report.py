"""Verify online plans against independent branches and compare 90-minute and 30-hour outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lookahead import ARMS, pick

HERE=Path(__file__).resolve().parent


def cost(x):
    return np.stack((x[...,0].sum(axis=-1)*.25,(x[...,1]>4).sum(axis=-1)*15,
                     (x[...,2]>2).sum(axis=-1)*15,x[...,1].mean(axis=-1)),axis=-1)


def summarize(root):
    metrics,episodes=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                key=dict(seed=seed,stage=stage,world=world)
                cell=Path(f"s{seed}")/stage/world
                folder=root/"e340_exit_lookahead"/cell
                with np.load(folder/"plan.npz") as f:
                    planned=dict(f)
                with np.load(root/"e339_last_delivery"/cell/"alternatives.npz") as f:
                    paths=f["paths"]
                    for k in ("day","member"):
                        np.testing.assert_array_equal(f[k],planned[k])
                    code=f["code"]
                with np.load(root/"e325_overnight"/cell/"neutral.npz") as f:
                    base=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
                with np.load(root/"e338_least_air"/cell/"water.npz") as f:
                    actual_water=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
                    pred_n,pred_do=f["pred_nh"],f["pred_do"]
                i=np.arange(len(code))
                active=code>0
                ids=i[active]
                times=planned["last"][ids]
                ref=planned["ref"]
                opts=planned["options"][active]
                p=planned["costs"][active]
                rr=ref[active]
                r=np.arange(len(ids))
                first=p[:,:,0]
                np.testing.assert_array_equal(first[:,:,3],pred_n[ids,times])
                np.testing.assert_array_equal(first[:,:,2],pred_do[ids,times]>2.)
                branch=paths[:,ids[:,None],times[:,None]+np.arange(6)].transpose(1,0,2,3)
                truth=np.stack([cost(branch[:,:,:end,:]) for end in range(1,7)],axis=2)
                truth[:,:,:,1:3]/=15
                anchor=paths[ref,i]
                np.testing.assert_array_equal(anchor,actual_water)
                for arm in ("water",*ARMS,"known_six"):
                    chosen=ref.copy()
                    if arm!="water":
                        rule="six_six" if arm=="known_six" else arm
                        costs=truth if arm=="known_six" else p
                        chosen[ids]=pick(costs,opts[:,:,0],rr,rule)
                        # Independent scalar check of both horizons and the physical tie break.
                        for j in r:
                            a=rr[j]
                            def feasible(k):
                                for t in ((0,5) if rule.startswith("six") else (0,)):
                                    if (costs[j,k,t,1:3]>costs[j,a,t,1:3]).any() or costs[j,k,t,3]>costs[j,a,t,3]+.05:
                                        return False
                                return True
                            end=5 if rule.endswith("six") else 0
                            best=min((k for k in range(5) if feasible(k)),
                                     key=lambda k:(costs[j,k,end,0],opts[j,k,0],k))
                            assert best==chosen[ids[j]]
                    selected=paths[chosen,i]
                    if arm=="six_six" and (folder/"live.npz").is_file():
                        with np.load(folder/"live.npz") as f:
                            np.testing.assert_array_equal(f["choice"][ids,times],chosen[ids])
                            for j,k in enumerate(("air","nh4","max_do")):
                                np.testing.assert_array_equal(f[k],selected[:,:,j])
                    for h,end in (("day",95),("total",120)):
                        b=cost(base[:,:end]).mean(axis=0)
                        d=cost(selected[:,:end]).mean(axis=0)-b
                        safe=(d[1:]<=[0.,0.,.05]).all()
                        pct=-100*d[0]/b[0]
                        metrics.append(dict(**key,arm=arm,horizon=h,air=d[0],nh=d[1],do=d[2],mean_nh4=d[3],
                                            saving_pct=pct,positive=safe and pct>0,half=safe and pct>=.5))
                    delta=cost(selected)-cost(anchor)
                    indices=chosen[ids]
                    pred=p[r,indices,5]-p[r,rr,5]
                    real=truth[r,indices,5]-truth[r,rr,5]
                    for j,k in enumerate(ids):
                        episodes.append(dict(**key,arm=arm,day=planned["day"][k],member=int(planned["member"][k]),
                                             choice=int(chosen[k]),anchor=int(ref[k]),predicted_90m_air=pred[j,0],
                                             actual_90m_air=real[j,0],actual_90m_nh=real[j,1]*15,actual_90m_do=real[j,2]*15,
                                             actual_90m_mean=real[j,3],air=delta[k,0],nh=delta[k,1],do=delta[k,2],
                                             mean_nh4=delta[k,3]))
    table=pd.DataFrame(metrics)
    prior=pd.read_csv(HERE.parent/"e339/metrics.csv").query("arm=='predicted'")
    one=table.query("arm=='one_one'").merge(prior,on=["seed","stage","world","horizon"],validate="one_to_one")
    for k in ("air","nh","do","mean_nh4","saving_pct"):
        np.testing.assert_allclose(one[k+"_x"],one[k+"_y"],rtol=0,atol=1e-8)
    table.to_csv(HERE/"metrics.csv",index=False)
    agg=table.groupby(["arm","seed","stage"])[["positive","half"]].all()
    both=agg.groupby(["arm","seed"]).all().add_suffix("_both")
    agg.join(both).to_csv(HERE/"by_seed.csv")
    pd.DataFrame(episodes).to_csv(HERE/"episodes.csv",index=False)
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    table.query("stage=='fit' and horizon=='total'").merge(six,on=["seed","world"]).to_csv(HERE/"six_conditions.csv",index=False)
    print(table.groupby(["arm","horizon"])[["positive","half"]].sum().to_string())
    print(both.groupby(level=0).sum().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
