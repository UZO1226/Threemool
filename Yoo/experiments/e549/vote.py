"""Choose among causal 45-minute proposals and bound the value of routing among them."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e547 import splits
rp=splits.rp
PROJECT="e549_first_flow_vote"
SOURCES=("original","same","cross")


def select(first_arm,flow):
    votes=(first_arm[:,None]==first_arm[None,:]).sum(1)
    nominal=votes.argmax(0)
    middle=np.median(flow,axis=0)
    physical=(flow==middle).argmax(0)
    return {"nominal":nominal,"median":physical}


def load_policy(root,seed,stage,world,case):
    folder=f"s{seed}"
    original=pd.read_csv(root/rp.PROJECT/folder/"decisions.csv")
    split=pd.read_csv(root/splits.PROJECT/folder/"decisions.csv")
    logs=[original,*[split[split.method==method] for method in SOURCES[1:]]]
    labels,flows=[],[]
    keys=list(zip(case[0],case[1]))
    support=None
    for log in logs:
        group=log.query("stage==@stage and world==@world").set_index(["day","member"])
        if support is not None:
            assert set(group.index)==support
        support=set(group.index)
        aligned=group.reindex(keys,fill_value=0)
        np.testing.assert_array_equal(aligned.plan//9,aligned.replan//9)
        labels.append(aligned.replan.to_numpy(int))
        flows.append(aligned.delta45.to_numpy(float))
    return np.stack(labels),np.stack(flows)


def run(root,seed):
    study=rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    metrics,bounds,actions,matched=[],[],[],[]
    ref=pd.read_csv(HERE.parent/"e544"/"bounds.csv").query("seed==@seed and shared and mode=='added'").set_index("stage")
    ref_metrics=[]
    for folder,m in (("e545","replan"),("e547","same"),("e547","cross")):
        prev=pd.read_csv(HERE.parent/folder/"metrics.csv").query("seed==@seed and method==@m")
        ref_metrics.append(prev.set_index(["stage","world","end"]))
    for stage in ("fit","check"):
        controls={k:[] for k in ("nominal","median")}
        menus={k:[] for k in ("whole","first","all")}
        cases=[]
        for world in rp.WORLDS:
            case,menu,_=rp.available.add_direction(root,study,seed,stage,world)
            data=rp.summarize(*case[:3],case[5],case[6])
            cases.append(case)
            rows=np.arange(len(case[0]))
            full,logged=load_policy(root,seed,stage,world,case)
            first=full//9
            route=menu[full,rows]
            flow=data.flow[0,route,rows]
            np.testing.assert_allclose(flow-data.flow[0,menu[0],rows],logged,rtol=0,atol=1e-9)
            for i,source in enumerate(SOURCES):
                for rec in rp.metrics(data,data.delta[route[i],rows],{}):
                    old=ref_metrics[i].loc[stage,world,rec["end"]]
                    np.testing.assert_allclose([rec[k] for k in ("saving","nh","do","mean_nh")],
                                               old[["saving","nh","do","mean_nh"]].to_numpy(float),atol=1e-8,rtol=0)
            choices=select(first,logged)
            actual=select(first,flow)
            for method,pick in choices.items():
                np.testing.assert_array_equal(pick,actual[method])
                label=full[pick,rows]
                controls[method].append((data,menu,{"replan":label},None))
                metrics.extend(rp.metrics(data,data.delta[menu[label,rows],rows],
                                          dict(seed=seed,stage=stage,world=world,method=method)))
                actions.extend(dict(seed=seed,stage=stage,world=world,method=method,day=d,member=j,
                                    source=SOURCES[src],arm=a,delta45=diff,disagreement=disagree)
                               for d,j,src,a,diff,disagree in zip(case[0],case[1],pick,label//9,
                                   flow[pick,rows]-flow[0],flow.max(0)!=flow.min(0)))
            menus["whole"].append(route)
            menus["first"].append(np.vstack([menu[9*a+suffix,rows] for a in first for suffix in range(9)]))
            menus["all"].append(menu)
        for method,cells in controls.items():
            cost,counts=rp.matched(cells)
            matched.extend(dict(seed=seed,stage=stage,method=method,**c) for c in counts)
            for w,cell,c in zip(rp.WORLDS,cells,cost):
                metrics.extend(rp.metrics(cell[0],c,dict(seed=seed,stage=stage,world=w,method=method+"_matched")))
        for k in ("whole","first","all"):
            v,route=rp.first.space.selection.evaluate(cases,menus[k],range(len(menus[k][0])),True)
            bounds.append(dict(seed=seed,stage=stage,mode=k,water=route is not None,saving=v if route is not None else np.nan,half=v>=.5-1e-8))
            if k!="all":
                separate=[rp.first.space.independent(c,arm,range(len(arm))) for c,arm in zip(cases,menus[k])]
                ceiling=min(value for value,_ in separate)
                assert v<=ceiling+2e-7
                if np.isfinite(ceiling):
                    routes=np.stack([r for _,r in separate],axis=1)
                    np.testing.assert_allclose(rp.first.bound.audit([(c,) for c in cases],routes,False),ceiling,atol=2e-7,rtol=0)
                bounds.append(dict(seed=seed,stage=stage,mode=k+"_independent",water=np.isfinite(ceiling),
                                   saving=ceiling if np.isfinite(ceiling) else np.nan,half=ceiling>=.5-1e-8))
            # The full learned controller may use distinct relative late flags for each world.
            if k=="all":
                assert (route is not None)==ref.loc[stage,"water"]
                if route is not None:
                    np.testing.assert_allclose(v,ref.loc[stage,"saving"],atol=2e-7,rtol=0)
                assert bounds[-3]["half"]<=bounds[-1]["half"]
        print(seed,stage,"constituent trajectories, physical votes and common bounds verified",flush=True)
    dst=root/PROJECT/f"s{seed}"
    dst.mkdir(parents=True,exist_ok=True)
    for n,rec in (("metrics",metrics),("bounds",bounds),("actions",actions),("matched",matched)):
        pd.DataFrame(rec).to_csv(dst/f"{n}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for n in ("metrics","bounds","actions","matched"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{n}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{n}.csv",index=False)
            if n=="metrics":
                d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
