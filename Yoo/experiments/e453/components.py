"""Cross true versus estimated full-horizon anchors and action contrasts."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e451"))
import effect

model,planner,direct,stable=effect.model,effect.planner,effect.direct,effect.stable
PROJECT="e453_anchor_contrast_information"
MODES=("estimated","anchor","contrast","both","full","own")


def choose(forecasts):
    values=[]
    for delta,volume in forecasts:
        scaled=delta.copy()
        scaled[...,0]*=100/volume
        values.append((scaled-stable.LIMIT)/stable.UNIT)
    cost=np.concatenate(values,axis=1)
    _,(i,)=direct.best_index(cost)
    plain=min(range(len(cost)),key=lambda j:(round(max(0.,cost[j].max()),10),round(cost[j,:,0].max(),10),j))
    assert i==plain
    return int(direct.IDS[i])


def combine(estimated, actual, mode):
    d,volume=estimated
    truth,base=actual
    anchor=truth[0] if mode in ("anchor","both") else d[0]
    contrast=(truth-truth[:1]) if mode in ("contrast","both") else (d-d[:1])
    combined=anchor+contrast
    if mode in ("both","estimated"):
        np.testing.assert_allclose(combined,truth if mode=="both" else d,atol=1e-8,rtol=0)
        # Preserve the exact tie behavior when reconstructing very small cost differences.
        combined=truth if mode=="both" else d
    return combined,(base if mode in ("anchor","both") else volume)


def run(root,seed,smoke):
    banks=[model.build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    folder=f"s{seed}"
    water=pd.read_csv(root/model.PROJECT/folder/"water.csv",float_precision="round_trip").set_index(
        ["stage","world","day","member","bit"]).sort_index()
    metrics,decisions=[],[]
    for stage in stable.STAGES:
        cases=[planner.prior.load(root,seed,stage,w) for w in stable.WORLDS]
        samples=[direct.extract(c) for c in cases]
        for key in ("day","member","code"):
            np.testing.assert_array_equal(getattr(cases[0],key),getattr(cases[1],key))
        days=cases[0].day.astype("datetime64[D]")
        blocked=np.unique(np.r_[days-1,days,days+1])
        eligible={d:[np.flatnonzero((b.day+1<d)&~np.isin(b.day,blocked)) for b in banks] for d in np.unique(days)}
        cross_world=[]
        for wi,(w,case) in enumerate(zip(stable.WORLDS,cases)):
            cell=stable.load(root,seed,stage,w)
            ids={m:np.zeros(len(days),int) for m in MODES}
            cold=0
            for r in np.flatnonzero(case.code):
                actual=[(s.outcomes[r]-s.neutral[r,None],s.neutral[r,:,0]) for s in samples]
                ids["full"][r]=choose(actual)
                ids["own"][r]=choose([actual[wi]])
                keep=eligible[days[r]]
                if not all(len(k) for k in keep):
                    cold+=1
                    continue
                obs=water.loc[stage,w,case.day[r],case.member[r]]
                pred=obs[["projected_nh","projected_do"]].to_numpy()
                x=cell.inputs[r]
                flow=case.actions[0,r,:2]
                step=14+6*((case.code[r]-1)//3)
                assert (obs.step==step).all()
                np.testing.assert_array_equal(flow,obs.flow.to_numpy())
                query=np.column_stack((np.broadcast_to(x,(2,6)),[step,step],flow,pred-x[3:5]))
                terms=model.immediate(flow,pred)
                estimated=[effect.estimate(b,k,query,terms,"anchored") for b,k in zip(banks,keep)]
                for mode in MODES[:4]:
                    ids[mode][r]=choose([combine(e,a,mode) for e,a in zip(estimated,actual)])
                assert ids["both"][r]==ids["full"][r]
            with np.load(root/effect.PROJECT/folder/f"{stage}_{w}_anchored.npz") as saved:
                np.testing.assert_array_equal(ids["estimated"],saved["mask"])
                original=saved["trace"]
                np.testing.assert_array_equal(original,case.paths[ids["estimated"],np.arange(len(days))])
            cross_world.append(ids["full"])
            for mode,masks in ids.items():
                current=case.paths[masks,np.arange(len(days))]
                delta=cell.delta[np.arange(len(days)),np.searchsorted(stable.MASKS,masks)].mean(0)
                for j,end in enumerate(stable.CONDITIONS):
                    d=delta[j]
                    pct=-100*d[0]/cell.air_base[j]
                    safe=(d[1:]<=stable.LIMIT[1:]+1e-9).all()
                    metrics.append(dict(seed=seed,stage=stage,world=w,mode=mode,endpoint=end,saving_pct=pct,safe=safe,
                                        half=safe and pct>=.5-1e-9,cold=cold,changed_paths=(original!=current).any(axis=(1,2)).sum(),
                                        **dict(zip(direct.MEASURES,d))))
                decisions.extend(dict(seed=seed,stage=stage,world=w,mode=mode,day=d,member=m,mask=k)
                                 for d,m,k in zip(case.day,case.member,masks))
            if smoke:
                print(seed,stage,w,"verified original, cost decomposition and independent action enumeration",flush=True)
                return
        np.testing.assert_array_equal(*cross_world)
        print(seed,stage,"complete",flush=True)
    dest=root/PROJECT/folder
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in (("metrics",metrics),("choices",decisions)):
        pd.DataFrame(data).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/"metrics.csv") for s in range(10,15)])
        d.to_csv(HERE/"metrics.csv",index=False)
        d.query("endpoint in ['day','carry']").groupby(["seed","mode","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
