"""Train a single four-decision policy from fully observed historical action branches."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e687"))
from sensor_tables import SIZE,SCALE,LIMIT,branches,node_options,prior,replay
from contexts import inputs
from check_history import physical,sensor

FIRST = node_options(2,(3,4))
MODES = ("joint","constant","frozen")
ENDS = prior.nearby.ENDS


def first_directions(observed):
    return np.stack([np.where(observed[:,axis]>0,hi,lo) for axis,lo,hi in FIRST],axis=1)


def historical_days(root,seed,world,pilot):
    src = root/"e678_unique_prefix_donors"/f"s{seed}"/world
    for file in sorted(src.glob("batch_*.npz")):
        with np.load(file) as f:
            day,member,code,off = (f[k] for k in ("day","member","code","neutral"))
        with np.load(root/"e681_both_first_supplies"/f"s{seed}"/world/file.name) as f:
            paths = f["paths"]
            active = code>0
            for field,expected in (("day",day),("code",code),("member",member)):
                np.testing.assert_array_equal(f[field],expected[active])
        rr = np.arange(active.sum())
        if len(rr):
            t = 14+6*((code[active]-1)//3)
            observed = prior.cluster.sensors(paths[0,rr,t-2],paths[0,rr,t-1])
            first = first_directions(observed)
            outcomes = []
            for direction in (0,1):
                p = paths[12*direction:12*(direction+1)]
                features,delta = inputs(code[active],p,off[active])
                arms = branches(features)
                outcomes.append(delta[rr[:,None],arms])
                if pilot and seed==11:
                    for i in rr:
                        np.testing.assert_array_equal(sensor(p[0,i],t[i]),observed[i])
                        for k in (0,935,959):
                            take = replay(k,features[i])
                            np.testing.assert_array_equal(take,arms[i,k])
                            direct = np.stack([physical(p[take,i],end)-physical(off[active][i],end) for end in ENDS])
                            np.testing.assert_allclose(direct,outcomes[-1][i,k],atol=1e-8)
            outcomes = np.stack(outcomes)
        for d in np.unique(day):
            at = day==d
            assert at.sum()==5 and np.unique(active[at]).size==1
            neutral = np.stack([physical(off[at],end) for end in ENDS],axis=1).mean(axis=0)
            valid = active[at].any()
            value = np.zeros((6,len(SIZE),2,4))
            if valid:
                use = np.flatnonzero(day[active]==d)
                for gate in range(6):
                    value[gate] = outcomes[first[use,gate],use].mean(axis=0)
            yield pd.Timestamp(str(d)),valid,neutral,value


def fit_rule(cost,available):
    # One joint budget for the same four seeds, both processes and both endpoints.
    flat = cost.reshape(6*len(SIZE),5,2,2,4)[available]
    gaps = np.maximum(0,((flat-LIMIT)/SCALE).max(axis=(2,3,4)))
    air = flat[...,0].max(axis=(2,3))
    complexity = SIZE[available%len(SIZE)]+(available//len(SIZE)>=2)
    choices = []
    for group in combinations(range(5),4):
        gap = gaps[:,group].max(axis=1).round(10)
        worst = air[:,group].max(axis=1).round(10)
        best = np.lexsort((available,complexity,worst,gap))[0]
        missing = next(i+10 for i in range(5) if i not in group)
        choices.append((gap[best],worst[best],complexity[best],available[best],missing))
    return min(choices),int((gaps<=1e-9).sum(axis=1).max())


def train(root,pilot):
    previous = pd.read_csv(HERE.parent/"e688/rules.csv").query("mode=='four'").set_index("cutoff").sort_index()
    cuts = pd.to_datetime(previous.index)
    if pilot:
        cuts = cuts[[-1]]
    bank = np.zeros((len(cuts),6,len(SIZE),5,2,2,4))
    support = [set() for _ in cuts]
    for seed in range(10,15):
        for model,world in enumerate(("raw","refit")):
            # Sort once and advance a prefix, keeping even inactive days in the denominator.
            values = sorted(historical_days(root,seed,world,pilot),key=lambda row:row[0])
            assert len(values)==len({r[0] for r in values})==45
            running = np.zeros((6,len(SIZE),2,4))
            base = np.zeros((2,4))
            count = 0
            active_days = set()
            for j,cut in enumerate(cuts):
                while count<len(values) and values[count][0]+pd.Timedelta(days=1)<cut:
                    d,active,neutral,delta = values[count]
                    if active:
                        active_days.add(d)
                    running += delta
                    base += neutral
                    count += 1
                if count:
                    v = running/count
                    v[...,0] = 100*running[...,0]/base[:,0]
                    bank[j,:,:,seed-10,model] = v
                support[j].update(active_days)
    all_rules = np.arange(6*len(SIZE))
    records = []
    for j,cut in enumerate(cuts):
        date = str(cut.date())
        n = len(support[j])
        old = int(previous.loc[date,"rule"])
        for mode,allowed in (("joint",all_rules),("constant",all_rules[:2*len(SIZE)]),
                             ("frozen",old+len(SIZE)*np.arange(6))):
            a,b,gap,air,omit,passed = -1,0,np.nan,np.nan,-1,-1
            if n>=2:
                (gap,air,_,k,omit),passed = fit_rule(bank[j],allowed)
                a,b = divmod(k,len(SIZE))
            records.append(dict(cutoff=date,mode=mode,days=n,first=a,tail=b,omitted=omit,
                                gap=gap,worst_air=air,max_passing_seeds=passed))
    policies = pd.DataFrame(records)
    if not pilot:
        policies.to_csv(HERE/"rules.csv",index=False)
    print(policies.tail(3).to_string(index=False),flush=True)
    return policies


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    train(args.root,args.pilot)
