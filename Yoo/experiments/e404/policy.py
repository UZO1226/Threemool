"""Fit and run a continuation policy with the next executable aeration direction."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e403"))
import direction as model

base = model.controller
capacity = model.capacity
PROJECT = "e404_authority_policy"


def selected_menu():
    results = pd.read_csv(model.HERE/"bounds.csv")
    assert len(results)==15 and not results.duplicated(["seed","menu"]).any()
    counts = results.groupby("menu").half.sum()
    return next(name for name in model.MENUS if counts[name]>=4)


def training_groups(root,seed,edges,menu):
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
        days = f["training_days"][:-1]
        assert len(days)==83 and pd.Timestamp(str(days[-1]))+pd.Timedelta(days=1)<pd.Timestamp(str(min(f["day"])))
    groups = []
    for world in model.pi.WORLDS:
        z,on,scaled,diff,ref = base.training_data(root,seed,days,world,edges)
        changes = []
        for d in days:
            with np.load(root/"e404_training_authority"/f"s{seed}"/world/(d+".npz")) as f:
                np.testing.assert_array_equal(f["day"],[d]*5)
                np.testing.assert_array_equal(f["member"],np.arange(5))
                changes.append(f["delta"])
        sign = np.sign(np.concatenate(changes)).astype(int)
        state = z+50*(sign+1)
        allowed = model.options(sign,menu)
        cost = scaled[np.arange(len(z))[:,None],allowed]
        groups.append((state,on,cost,diff,ref))
    return groups


def fit(groups,menu,seed,*,direction_only=False):
    if direction_only:
        groups = [(z-z%50,on,cost,diff,ref) for z,on,cost,diff,ref in groups]
    keys = np.unique(np.concatenate([z[on] for z,on,*_ in groups]))
    grouped = [np.stack([cost[on&(z==i)].sum(0) for i in keys]) for z,on,cost,*_ in groups]
    _,score,picks = capacity.optimize(np.concatenate(grouped,axis=2))
    table = np.full(150,base.CUT,int)
    if picks is not None:
        choices = model.options(keys//50-1,menu)[np.arange(len(keys)),picks]
        table[keys] = model.mag.IDS[choices]
        worst = []
        for z,on,_,diff,ref in groups:
            indices = np.array([model.mag.MENU.index(base.NAMES[a]) for a in table[z]])
            d = diff[np.arange(len(z)),indices].mean(0)
            assert (d[:,1:]<=capacity.LIMIT[1:]+1e-8).all()
            worst.extend(-100*d[:,0]/ref[:,:,0].mean(0))
        np.testing.assert_allclose(score,min(worst),rtol=0,atol=1e-7)
    if menu=="all" and not direction_only:
        baseline = pd.read_csv(base.HERE/"rules.csv").query("seed==@seed").training_optimum.iloc[0]
        assert score is not None and score>=baseline-1e-7
    if direction_only:
        table = np.repeat(table[::50],50)
    return table,keys,score


def replay(study,world,codes,edges,table,state,expected,paths,logged):
    starts = np.where(codes,6*((codes-1)//3)+12,120)
    before = np.zeros((len(codes),3))
    visits = np.zeros((len(codes),2),int)
    actions = np.zeros(len(codes),int)
    def decide(t,obs,log,base_flow,goal,candidate,accepted):
        init = np.flatnonzero(t==starts)
        if len(init):
            before[init] = np.column_stack((obs[init,0],obs[init,2:5].max(1),base_flow[init]))
            visits[init,0] += 1
        rows = np.flatnonzero(t==starts+1)
        if len(rows):
            now = np.column_stack((obs[rows,0],obs[rows,2:5].max(1))).astype(float)
            delta = np.where(accepted[rows],candidate[rows]-base_flow[rows],0.)
            np.testing.assert_array_equal(delta,logged[rows])
            label = model.mag.encode(now-before[rows,:2],log[-1][rows,0]<before[rows,2],edges)["magnitude"]
            label += 50*(np.sign(delta).astype(int)+1)
            np.testing.assert_array_equal(label,state[rows])
            actions[rows] = table[label]
            visits[rows,1] += 1
        current = np.where(t==starts,base.CUT,actions)
        use = (((current&1)>0)&(candidate<base_flow))|(((current&2)>0)&(candidate>base_flow))
        return (t>=starts)&(t<starts+6)&use
    trace,_ = model.pi.simulate(study,world,study.dates["check"],codes,"both",initial_pulse=False,recovery_switch=decide)
    np.testing.assert_array_equal(visits,np.repeat((codes>0)[:,None],2,axis=1))
    np.testing.assert_array_equal(actions,expected)
    np.testing.assert_array_equal(trace,paths[actions,np.arange(len(codes))])
    return trace


def randomized(values,active,actions,strata):
    total = values[0,~active].sum(0)
    for s in np.unique(strata[active]):
        mask = active&(strata==s)
        freq = np.bincount(actions[mask],minlength=4)/mask.sum()
        total += freq @ values[:,mask].sum(axis=1)
    return total/len(active)


def run(root,seed):
    menu = selected_menu()
    edges,_ = model.mag.boundaries(root,seed)
    groups = training_groups(root,seed,edges,menu)
    table,keys,score = fit(groups,menu,seed)
    simple,simple_keys,simple_score = fit(groups,menu,seed,direction_only=True)
    if simple_score is not None:
        assert score is not None and simple_score<=score+1e-7
    study = model.pi.HistoricalStudy(seed,root/PROJECT)
    records = [dict(seed=seed,menu=menu,cell=i,seen=i in keys,choice=base.NAMES[a],training_optimum=score)
               for i,a in enumerate(table)]
    simple_rules = [dict(seed=seed,menu=menu,sign=i-1,seen=50*i in simple_keys,choice=base.NAMES[simple[50*i]],
                         training_optimum=simple_score) for i in range(3)]
    decisions,metrics = [],[]
    for world in model.pi.WORLDS:
        on,labels,_,paths,neutral = model.mag.read(root,seed,"check",world,edges)
        with np.load(root/model.PROJECT/f"s{seed}"/("check_"+world+".npz")) as f:
            codes,day,member,delta = (f[k] for k in ("code","day","member","delta"))
        np.testing.assert_array_equal(codes>0,on)
        sign = np.sign(delta).astype(int)
        z = labels["magnitude"]+50*(sign+1)
        picks = np.where(on,table[z],0)
        trace = replay(study,world,codes,edges,table,z,picks,paths,delta)
        model.pi.publish(study.out/(world+".npz"),day=day,member=member,code=codes,action=picks,trace=trace)
        simple_picks = np.where(on,simple[z],0)
        simple_trace = replay(study,world,codes,edges,simple,z,simple_picks,paths,delta)
        model.pi.publish(study.out/("sign_"+world+".npz"),day=day,member=member,code=codes,action=simple_picks,trace=simple_trace)
        decisions.extend(dict(seed=seed,world=world,day=d,member=m,active=b,sign=s,cell=k,seen=k in keys,
                              choice=base.NAMES[a],direction_choice=base.NAMES[basic]) for d,m,b,s,k,a,basic in zip(day,member,on,sign,z,picks,simple_picks))
        for end in capacity.ENDS:
            ref = capacity.report.physical(neutral,end).mean(0)
            v = capacity.report.physical(paths,end)
            avg = {base.NAMES[a]:v[a].mean(0) for a in model.mag.IDS}
            avg.update(rule=capacity.report.physical(trace,end).mean(0),random=randomized(v,on,picks,np.zeros(len(on))),
                       sign_random=randomized(v,on,picks,sign))
            avg["direction_only"] = capacity.report.physical(simple_trace,end).mean(0)
            for name,physical in avg.items():
                d = physical-ref
                pct = -100*d[0]/ref[0]
                safe = np.all(d[1:]<=capacity.LIMIT[1:]+1e-9)
                metrics.append(dict(seed=seed,world=world,method=name,end=end,saving_pct=pct,safe=safe,half=safe and pct>=.5,
                                    **dict(zip(capacity.report.MEASURES,d))))
    for name,rows in (("metrics",metrics),("decisions",decisions),("rules",records),("direction_rules",simple_rules)):
        pd.DataFrame(rows).to_csv(study.out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    arg=p.parse_args()
    if arg.seed is None:
        base.summarize(arg.root,project=PROJECT,out=HERE)
        pd.concat([pd.read_csv(arg.root/PROJECT/f"s{s}/direction_rules.csv") for s in range(10,15)]).to_csv(
            HERE/"direction_rules.csv",index=False)
    else:
        run(arg.root,arg.seed)
