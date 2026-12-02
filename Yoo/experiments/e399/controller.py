"""Fit a magnitude table on earlier paired branch costs and replay its online actions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e398"))
import magnitude as mag
sys.path.insert(0,str(HERE.parent/"e369"))
from timed import pi

capacity, IDS, NAMES = mag.capacity, mag.IDS, mag.NAMES
PROJECT = "e399_trained_magnitude"
CUT = NAMES.index("cut")


def training_data(root,seed,days,world,edges,cutpoint=None):
    labels,active,costs,bases = [],[],[],[]
    for day in days:
        file = Path(f"s{seed}")/world/(day+".npz")
        with np.load(root/"e393_probe_costs"/file) as obs, np.load(root/"e380_action_values"/file) as old, \
             np.load(root/"e385_start_authority"/file) as first:
            for f in (obs,first):
                for k in ("member","day","code"):
                    np.testing.assert_array_equal(f[k],old[k])
            on = obs["code"]>0
            actual = obs["response"][:,0]
            neutral = first["authority"][:,0]
            assert np.all(actual[on] <= neutral[on])
            state = mag.encode(obs["response"][:,1:],actual<neutral,edges)["magnitude"]
            if cutpoint is not None:
                nh4 = old["x"][:,0]+obs["response"][:,1]
                state += 50*(nh4>cutpoint)
            labels.extend(state)
            active.extend(on)
            costs.append(obs["cost"][IDS].swapaxes(0,1))
            bases.append(old["cost"][0])
    cost,base = np.concatenate(costs),np.concatenate(bases)
    diff = cost-base[:,None]
    assert not diff[~np.array(active)].any()
    scaled = diff.copy()
    scaled[...,0] *= 100/base[:,:,0].mean(axis=0)
    return np.array(labels),np.array(active),scaled/len(base),diff,base


def train(root,seed,edges,cutpoint=None):
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
        days = f["training_days"][:-1]
        assert len(days)==83 and pd.Timestamp(str(days[-1]))+pd.Timedelta(days=1)<pd.Timestamp(str(min(f["day"])))
    cells = {w:training_data(root,seed,days,w,edges,cutpoint) for w in pi.WORLDS}
    states = np.unique(np.concatenate([z[on] for z,on,*_ in cells.values()]))
    group = [np.stack([c[on&(z==i)].sum(0) for i in states]) for z,on,c,_,_ in cells.values()]
    _,optimum,picks = capacity.optimize(np.concatenate(group,axis=2))
    table = np.full(50 if cutpoint is None else 100,CUT,int)
    if picks is not None:
        table[states] = IDS[picks]
    train_scores = []
    for z,active,_,diff,base in cells.values():
        indices = np.array([np.flatnonzero(IDS==a)[0] for a in table[z]])
        delta = diff[np.arange(len(z)),indices].mean(0)
        if picks is not None:
            assert np.all(delta[:,1:]<=capacity.LIMIT[1:]+1e-8)
        train_scores.extend(-100*delta[:,0]/base[:,:,0].mean(0))
    if optimum is not None:
        np.testing.assert_allclose(optimum,min(train_scores),atol=1e-8,rtol=0)
    return table,states,optimum


def replay(study,world,day,codes,edges,table,labels,expected,paths,cutpoint=None):
    start = np.where(codes,6*((codes-1)//3)+12,120)
    pre = np.zeros((len(day),3))
    picks = np.zeros(len(day),int)
    visits = np.zeros((len(day),2),int)
    def switch(t,obs,log,base,goal,candidate,accepted):
        init = np.flatnonzero(start==t)
        if len(init):
            pre[init] = np.column_stack((obs[init,0],obs[init,2:5].max(axis=1),base[init]))
            visits[init,0] += 1
        rows = np.flatnonzero(start+1==t)
        if len(rows):
            now = np.column_stack((obs[rows,0],obs[rows,2:5].max(axis=1))).astype(float)
            labels_now = mag.encode(now-pre[rows,:2],log[-1][rows,0]<pre[rows,2],edges)["magnitude"]
            if cutpoint is not None:
                np.testing.assert_array_equal((now-pre[rows,:2])[:,0]+pre[rows,0],now[:,0])
                labels_now += 50*(now[:,0]>cutpoint)
            np.testing.assert_array_equal(labels_now,labels[rows])
            picks[rows] = table[labels_now]
            visits[rows,1] += 1
        mode = np.where(start==t,CUT,picks)
        use = (((mode&1)>0)&(candidate<base))|(((mode&2)>0)&(candidate>base))
        return (t>=start)&(t<start+6)&use
    trace,_ = pi.simulate(study,world,study.dates["check"],codes,"both",initial_pulse=False,recovery_switch=switch)
    np.testing.assert_array_equal(visits,np.repeat((codes>0)[:,None],2,axis=1))
    np.testing.assert_array_equal(picks,expected)
    np.testing.assert_array_equal(trace,paths[picks,np.arange(len(day))])
    return trace


def run(root,seed,*,cutpoint=None,project=PROJECT):
    edges,_ = mag.boundaries(root,seed)
    table,states,opt = train(root,seed,edges,cutpoint)
    study = pi.HistoricalStudy(seed,root/project)
    rules = [dict(seed=seed,cell=i,seen=i in states,choice=NAMES[a],training_optimum=opt)
             for i,a in enumerate(table)]
    metrics, decisions = [],[]
    for world in pi.WORLDS:
        day,member,codes,_ = mag.observed.directions.load(root,seed,"check",world)
        active,labels,_,paths,neutral = mag.read(root,seed,"check",world,edges)
        z = labels["magnitude"]
        if cutpoint is not None:
            rows = np.flatnonzero(active)
            t = 6*((codes[rows]-1)//3)+12
            z[rows] += 50*(paths[0,rows,t,1].astype(np.float32).astype(float)>cutpoint)
            with np.load(root/PROJECT/f"s{seed}"/(world+".npz")) as old:
                old_rules = pd.read_csv(HERE/"rules.csv").query("seed==@seed").sort_values("cell")
                labels_old = np.array([NAMES.index(a) for a in old_rules.choice])
                np.testing.assert_array_equal(np.where(active,labels_old[z%50],0),old["action"])
                assert opt is not None and opt>=old_rules.training_optimum.iloc[0]-1e-7
        picks = np.where(active,table[z],0)
        trace = replay(study,world,day,codes,edges,table,z,picks,paths,cutpoint)
        pi.publish(study.out/(world+".npz"),day=day,member=member,code=codes,action=picks,trace=trace)
        decisions.extend(dict(seed=seed,world=world,day=d,member=m,active=on,cell=i,seen=i in states,
                              choice=NAMES[a]) for d,m,on,i,a in zip(day,member,active,z,picks))
        freq = np.bincount(picks[active],minlength=4)/active.sum()
        for end in capacity.ENDS:
            base = capacity.report.physical(neutral,end)
            vals = capacity.report.physical(paths,end)
            avg = {"rule":capacity.report.physical(trace,end).mean(0),
                   "random":((vals[:,active].sum(axis=1)*freq[:,None]).sum(0)+vals[0,~active].sum(0))/len(day)}
            avg.update((NAMES[a],vals[a].mean(0)) for a in IDS)
            for method,physical in avg.items():
                d = physical-base.mean(0)
                pct = -100*d[0]/base[:,0].mean()
                safe = np.all(d[1:]<=capacity.LIMIT[1:]+1e-9)
                metrics.append(dict(seed=seed,world=world,end=end,method=method,saving_pct=pct,safe=safe,
                                    half=safe and pct>=.5,**dict(zip(capacity.report.MEASURES,d))))
    for name,rows in (("rules",rules),("metrics",metrics),("decisions",decisions)):
        pd.DataFrame(rows).to_csv(study.out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


def summarize(root,*,project=PROJECT,out=HERE):
    for name in ("rules","metrics","decisions"):
        df = pd.concat([pd.read_csv(root/project/f"s{s}"/(name+".csv")) for s in range(10,15)])
        df.to_csv(out/(name+".csv"),index=False)
        if name=="metrics":
            fixed = pd.read_csv(HERE.parent/"e392/fixed.csv").query("prefix=='cut' and stage=='check'")
            new = df[df.method.isin(mag.MENU)].merge(fixed,left_on=["seed","world","end","method"],
                right_on=["seed","world","end","arm"],validate="one_to_one")
            assert len(new)==60
            for col in ("saving_pct","safe","half"):
                np.testing.assert_allclose(new[col+"_x"],new[col+"_y"],atol=1e-8,rtol=0)
            df.groupby(["method","seed"]).half.all().to_csv(out/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    arg=p.parse_args()
    if arg.seed is None:
        summarize(arg.root)
    else:
        run(arg.root,arg.seed)
