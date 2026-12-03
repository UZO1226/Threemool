"""Score only the action being executed by attainable losses on matched past days."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e547 import first_bound, splits

rp=splits.rp
PROJECT="e550_recourse_regret"
METHODS=("first","late","both")


def attained(delta,volume,options,group_ids):
    # Option by donor by endpoint by physical metric.
    normalized=delta.copy()
    normalized[:,:,:,0]*=100/volume[None,:,:]
    stable=rp.policies.fb.prior.effect.stable
    normalized=(normalized-stable.LIMIT)/stable.UNIT
    violation,air=rp.policies.fb.prior.direct.scores(normalized)
    losses,bills=[],[]
    for mask in group_ids:
        subset=np.flatnonzero(np.isin(options,mask))
        v=violation[subset].min(0)
        a=np.where(violation[subset]==v,air[subset],np.inf).min(0)
        losses.append(v)
        bills.append(a)
    losses=np.stack(losses)
    regret=losses-losses.min(0)
    assert (regret>=0.).all() and (regret.min(0)==0.).all()
    return regret.mean(1),np.mean(bills,axis=1)


def check_scores():
    rng=np.random.default_rng(50)
    costs=rng.normal(size=(6,5,2,4))
    vol=rng.uniform(100.,500.,size=(5,2))
    labels=np.array([0,2,4,6,8,10])
    groups=[labels[:3],labels[3:]]
    loss,bill=attained(costs,vol,labels,groups)
    reference=[]
    for day in range(5):
        values=[]
        for route in range(6):
            rows=[]
            for end in range(2):
                air,nh,do,mean=costs[route,day,end]
                rows.append(((100*air/vol[day,end]+.5)/.5,nh/15,do/15,(mean-.05)/.05))
            value=max(0.,np.max(rows))
            air=max(v[0] for v in rows)
            values.append((round(value,10),round(air,10)))
        reference.append([min(values[:3]),min(values[3:])])
    reference=np.asarray(reference)
    violations=reference[:,:,0]
    np.testing.assert_allclose(loss,(violations-violations.min(1)[:,None]).mean(0),atol=1e-10)
    np.testing.assert_allclose(bill,reference[:,:,1].mean(0),atol=1e-10)


class Controller:
    def __init__(self,method,selectors):
        self.method=method
        self.selectors=selectors

    def __call__(self,histories,ctx,slot,ids,preferred,x,date,blocked):
        base=rp.choose(histories,ctx,slot,ids,preferred,x,date,blocked)
        new_first=self.method in ("first","both")
        new_late=self.method in ("late","both")
        if not base[1] or (slot==0 and (len(ids)!=36 or not new_first)) or (slot>0 and not new_late):
            return base
        width=(9,3,1)[slot]
        latest=base[2]
        if slot==0:
            split_results=[s(histories,ctx,0,ids,preferred,x,date,blocked) for s in self.selectors]
            latest=max([latest,*[value[2] for value in split_results]])
            proposals=[base[0]//9,*[value[0]//9 for value in split_results]]
        else:
            proposals=[base[0]//width,*list(ids[::width]//width)]
        groups=list(dict.fromkeys(proposals))
        if len(groups)==1:
            return base[0],base[1],latest
        grouped=[ids[ids//width==g] for g in groups]
        options=np.concatenate(grouped)
        losses,bills=[],[]
        for h in histories:
            menu=h.menu(*ctx)
            features=np.column_stack((h.data.features[slot,menu[preferred],h.rows],h.extras(ctx[1]%2)))
            near=rp.neighbors(h,features,date,blocked,x)
            l,a=attained(h.data.delta[menu[options][:,near],near],h.data.neutral[near,:,0],options,grouped)
            losses.append(l)
            bills.append(a)
        robust=np.round(np.max(losses,axis=0),10)
        air=np.round(np.max(bills,axis=0),10)
        j=min(range(len(groups)),key=lambda i:(robust[i],air[i],i))
        chosen=grouped[j]
        default=base[0] if base[0] in chosen else int(chosen[0])
        result=rp.choose(histories,ctx,slot,chosen,default,x,date,blocked)
        assert result[0]//width==groups[j]
        # Split estimators can use additional eligible dates in deciding which first options exist.
        return result[0],result[1],max(latest,result[2])


def run(root,seed,pilot):
    study=rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    histories=[rp.history(root,seed,w,False) for w in rp.WORLDS]
    splits_cache=[splits.Selector(cross) for cross in (False,True)]
    records,decisions,blocks=[],[],[]
    old=pd.read_csv(HERE.parent/"e545"/"decisions.csv").query("seed==@seed")
    prior=pd.read_csv(HERE.parent/"e547"/"decisions.csv").query("seed==@seed")
    for stage in ("fit","check"):
        early={}
        for method in METHODS:
            strategy=Controller(method,splits_cache)
            cells=[rp.evaluate(root,seed,stage,w,study,histories,strategy) for w in rp.WORLDS]
            expected,perms=rp.matched(cells)
            blocks.extend(dict(seed=seed,stage=stage,method=method,**d) for d in perms)
            for world,(data,menu,plans,log),cost in zip(rp.WORLDS,cells,expected):
                df=pd.DataFrame(log).set_index(["day","member"]).sort_index()
                ref=old.query("stage==@stage and world==@world").set_index(["day","member"]).sort_index()
                np.testing.assert_array_equal(df.index,ref.index)
                if method=="late":
                    np.testing.assert_array_equal(df.plan,ref.plan)
                else:
                    options=[ref.plan//9]
                    for source in ("same","cross"):
                        group=prior.query("stage==@stage and world==@world and method==@source").set_index(["day","member"]).sort_index()
                        np.testing.assert_array_equal(df.index,group.index)
                        options.append(group.plan//9)
                    assert np.any(np.array(options)==np.array(df.plan//9),axis=0).all()
                    if method=="first":
                        early[world]=df.plan
                    else:
                        np.testing.assert_array_equal(df.plan,early[world])
                decisions.extend(dict(method=method,**d) for d in log)
                row=np.arange(len(data.day))
                for k,c in ((method,data.delta[menu[plans["replan"],row],row]),(method+"_matched",cost)):
                    records.extend(rp.metrics(data,c,dict(seed=seed,stage=stage,world=world,method=k)))
        print(seed,stage,"reachable losses, three proposal sources, common first actions and physical trajectories verified",flush=True)
        if pilot:
            return
    dst=root/PROJECT/f"s{seed}"
    dst.mkdir(parents=True,exist_ok=True)
    for name,items in (("metrics",records),("decisions",decisions),("matched",blocks)):
        pd.DataFrame(items).to_csv(dst/f"{name}.csv",index=False)


def required_changes(decisions):
    cases=pd.read_csv(HERE.parent/"e548"/"necessity.csv").query("method=='original' and kind=='physical'")
    ref=pd.read_csv(HERE.parent/"e545"/"decisions.csv")
    key=["seed","stage","day","member"]
    base=ref.pivot(index=key,columns="world",values="delta45")
    records=[]
    for method in METHODS:
        current=decisions[decisions.method==method].pivot(index=key,columns="world",values="delta45")
        diff=(current-base).reindex(pd.MultiIndex.from_frame(cases[key]))
        assert diff.notna().all().all()
        for row,change in zip(cases.itertuples(),diff.itertuples()):
            records.append(dict(seed=row.seed,stage=row.stage,day=row.day,member=row.member,method=method,
                                mandatory_all=row.mandatory_all,raw_change=change.raw,refit_change=change.refit,
                                changed=abs(change.raw)>1e-8 or abs(change.refit)>1e-8))
    pd.DataFrame(records).to_csv(HERE/"required.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    check_scores()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
        if not a.pilot:
            first_bound.run(a.root,a.seed,PROJECT,METHODS)
    else:
        for name in ("metrics","decisions","matched","first_bound"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="decisions":
                required_changes(d)
            if name=="metrics":
                d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                rp.policies.guard.six_conditions(d.rename(columns={"saving":"saving_pct"})).to_csv(HERE/"six_conditions.csv",index=False)
