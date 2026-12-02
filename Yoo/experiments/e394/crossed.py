"""Exchange only the observed first-step response between paired cut and neutral prefixes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e393"))
import choose

pi, value = choose.pi, choose.value
PREFIXES = ("off","cut")
PROJECT = "e394_crossed_probe"


def replay_neutral(study,world,day,member,codes,starts,learned,expected,paths):
    first = np.zeros((len(day),9))
    picks = np.zeros(len(day),int)
    visits = np.zeros((len(day),2),int)
    def switch(t,obs,log,base,goal,candidate,accepted):
        init = np.flatnonzero(starts==t)
        if len(init):
            move = np.where(accepted[init],candidate[init]-base[init],0.)
            first[init] = np.column_stack((choose.online.observed_query(t,init,obs,log),base[init],
                                           goal[init]-base[init],move))
            visits[init,0] += 1
        rows = np.flatnonzero(starts+1==t)
        if len(rows):
            np.testing.assert_array_equal(log[-1][rows,0],first[rows,6])
            current = np.column_stack((obs[rows,0],obs[rows,2:5].max(1))).astype(float)
            actions,_ = choose.decide(first[rows],current-first[rows,:2],learned)
            picks[rows] = actions[:,1]
            visits[rows,1] += 1
        take = (((picks&1)>0)&(candidate<base)) | (((picks&2)>0)&(candidate>base))
        return (t>starts)&(t<starts+6)&take
    trace,_ = pi.simulate(study,world,study.dates["check"],codes,"both",initial_pulse=False,recovery_switch=switch)
    np.testing.assert_array_equal(visits,np.tile((codes>0)[:,None],(1,2)))
    np.testing.assert_array_equal(picks,expected)
    np.testing.assert_array_equal(trace,paths[picks,np.arange(len(day))])
    pi.publish(study.out/(world+".npz"),day=day,member=member,code=codes,choice=picks,trace=trace)


def run(root,seed,out):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    learned = choose.learn(root,seed)
    metrics,counts,decisions,responses = [],[],[],[]
    for world in value.WORLDS:
        day,member,codes,arms = value.directions.load(root,seed,"check",world)
        starts = np.where(codes,6*((codes-1)//3)+12,120)
        rows = np.flatnonzero(codes)
        t = starts[rows]
        with np.load(root/"e385_start_authority"/f"s{seed}"/("check_"+world+".npz")) as f:
            for field,val in (("day",day),("member",member),("code",codes)):
                np.testing.assert_array_equal(f[field],val)
            pre = np.column_stack((value.features(arms["off"],starts),f["authority"]))
        paths,after,choice,water = {},{},{},{}
        for source in PREFIXES:
            with np.load(root/"e392_single_step_probe"/f"s{seed}"/"check"/world/(source+".npz")) as f:
                for field,val in (("day",day),("member",member),("code",codes)):
                    np.testing.assert_array_equal(f[field],val)
                paths[source] = f["paths"]
            after[source] = paths[source][0,rows,t,1:].astype(np.float32).astype(float)
            resp = after[source]-pre[rows,:2]
            actions,water[source] = choose.decide(pre[rows],resp,learned)
            choice[source] = np.zeros(len(day),int)
            choice[source][rows] = actions[:,1]
        with np.load(root/choose.PROJECT/f"s{seed}"/(world+".npz")) as f:
            np.testing.assert_array_equal(choice["cut"],f["picks"][:,1])
            np.testing.assert_array_equal(paths["cut"][choice["cut"],np.arange(len(day))],f["trace"])
        np.testing.assert_array_equal(water["off"],water["cut"])
        moved = paths["off"][0,rows,t,0]!=paths["cut"][0,rows,t,0]
        sensed = (after["off"]!=after["cut"]).any(1)
        changed = choice["off"][rows]!=choice["cut"][rows]
        assert not (sensed & ~moved).any() and not (changed & ~sensed).any()
        for j,i in enumerate(rows):
            responses.append(dict(seed=seed,world=world,day=day[i],member=member[i],
                                  first_flow_delta=paths["cut"][0,i,t[j],0]-paths["off"][0,i,t[j],0],
                                  nh4_delta=after["cut"][j,0]-after["off"][j,0],
                                  do_delta=after["cut"][j,1]-after["off"][j,1],
                                  choice_changed=changed[j]))
        counts.append(dict(seed=seed,world=world,active=len(rows),different_air=moved.sum(),
                           different_sensor=sensed.sum(),different_choice=changed.sum()))
        replay_neutral(study,world,day,member,codes,starts,learned,choice["off"],paths["off"])
        for src,picks in choice.items():
            decisions.extend(dict(seed=seed,world=world,day=d,member=m,sensor=src,choice=value.NAMES[a])
                             for d,m,a in zip(day,member,picks))
            for physical,admissible in paths.items():
                selected = admissible[picks,np.arange(len(day))]
                for end in (95,120):
                    base = value.physical(arms["off"],end)
                    delta = (value.physical(selected,end)-base).mean(0)
                    pct = -100*delta[0]/base[:,0].mean()
                    safe = (delta[1:]<=[0.,0.,.05]).all()
                    metrics.append(dict(seed=seed,world=world,physical=physical,sensor=src,end=end,
                                        saving_pct=pct,safe=safe,half=safe and pct>=.5,
                                        **dict(zip(value.directions.old.scores.MEASURES,delta))))
    out.mkdir(parents=True,exist_ok=True)
    for name,records in (("metrics",metrics),("changes",counts),("decisions",decisions),("sensor_response",responses)):
        pd.DataFrame(records).to_csv(out/(name+".csv"),index=False)


def summarize(root):
    raw = root/PROJECT
    for name in ("metrics","changes","decisions","sensor_response"):
        df = pd.concat([pd.read_csv(raw/f"s{s}"/(name+".csv")) for s in range(10,15)],ignore_index=True)
        df.to_csv(HERE/(name+".csv"),index=False)
    metrics = pd.read_csv(HERE/"metrics.csv")
    old = pd.read_csv(choose.HERE/"metrics.csv").query("method=='response'")
    keys = ["seed","world","end"]
    new = metrics.query("physical=='cut' and sensor=='cut'").set_index(keys).sort_index()
    old = old.set_index(keys).sort_index()
    for name in ("half","safe","saving_pct",*value.directions.old.scores.MEASURES):
        np.testing.assert_allclose(new[name],old[name],atol=1e-8,rtol=0)
    rows = []
    for key,g in metrics.groupby(keys):
        v = g.set_index(["physical","sensor"])
        for name in ("saving_pct",*value.directions.old.scores.MEASURES):
            a,b,c,d = [v.loc[k,name] for k in (("off","off"),("off","cut"),("cut","off"),("cut","cut"))]
            physical = ((c-a)+(d-b))/2
            sensor = ((b-a)+(d-c))/2
            np.testing.assert_allclose(physical+sensor,d-a,atol=1e-9,rtol=0)
            rows.append(dict(zip(keys,key),metric=name,physical=physical,sensor=sensor,total=d-a))
    pd.DataFrame(rows).to_csv(HERE/"paired_differences.csv",index=False)
    metrics.groupby(["physical","sensor","seed"]).half.all().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    if args.seed is None:
        summarize(args.root)
    else:
        run(args.root,args.seed,args.root/PROJECT/f"s{args.seed}")
