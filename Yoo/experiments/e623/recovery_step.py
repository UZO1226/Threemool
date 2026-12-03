"""Replay a guarded one-step correction after the last fixed supply decision."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e620 import phases
from e355 import strength

prior = phases.prior
pi = prior.part.late.tree.dose.pi
capacity = strength.capacity
PROJECT = "e623_first_recovery_step"
WORLDS = ("raw","refit")
STAGES = ("fit","check")
SIGNALS = ("nh","max_do","previous_nh","previous_air","base","target","candidate","accepted")


def frozen(root,seed,stage,world,sensors,anchors):
    key = seed,stage,world
    (day,member,routes,paths,neutral),code,_ = prior.scalar_case(root,*key)
    ix = pd.MultiIndex.from_arrays([day,member],names=phases.ID)
    program = sensors.get_group(key).set_index(phases.ID).reindex(ix).program.fillna(0).to_numpy(int)
    action = anchors.get_group(key).set_index(phases.ID).reindex(ix).a0.fillna(0).to_numpy(int)
    choices = prior.part.late.options(program)
    rr = np.arange(len(code))
    mask = routes[27+choices[rr,action],rr]
    assert ((mask>=0)&(mask<16)).all()
    return day,member,code,mask,paths[mask,rr,:120],neutral[:,:120]


def simulate(study,stage,world,code,mask,adjust):
    start = np.where(code>0,12+6*((code-1)//3),200)
    recorded = np.full((len(code),len(SIGNALS)),np.nan)
    def switch(t,obs,log,base,goal,candidate,accepted):
        use = (start==t)&(candidate<base)
        for j in range(4):
            slot = start+2+j==t
            high = (mask & (1<<j))!=0
            use[slot] = np.where(high[slot],candidate[slot]>base[slot],candidate[slot]<base[slot])
        rows = np.flatnonzero(start+6==t)
        if len(rows):
            recorded[rows] = np.column_stack((obs[rows,0],obs[rows,2:5].max(axis=1),
                  log[-2][rows,1].astype("f4"),log[-1][rows,0],base[rows],goal[rows],candidate[rows],accepted[rows]))
            use[rows] = adjust
        return use
    trace,_ = pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,recovery_switch=switch)
    return trace,recorded


def validate(fixed,changed,signals,ref,code):
    np.testing.assert_array_equal(fixed,ref)
    live = np.flatnonzero(code)
    t = 18+6*((code[live]-1)//3)
    common = np.arange(120)<np.where(code,18+6*((code-1)//3),120)[:,None]
    np.testing.assert_array_equal(changed[common],fixed[common])
    assert np.isnan(signals[code==0]).all() and np.isfinite(signals[live]).all()
    nh,oxygen,prev_nh,prev_air,base,target,candidate,accepted = signals[live].T
    np.testing.assert_array_equal(nh,fixed[live,t-1,1].astype("f4"))
    np.testing.assert_array_equal(oxygen,fixed[live,t-1,2].astype("f4"))
    np.testing.assert_array_equal(prev_nh,fixed[live,t-2,1].astype("f4"))
    np.testing.assert_array_equal(prev_air,fixed[live,t-1,0])
    np.testing.assert_allclose(target,pi.pi_target(prev_air,nh,prev_nh),rtol=0,atol=1e-9)
    want = pi.limits(base,target,"both")
    allowed = pi.inside(candidate-base,want-base)
    np.testing.assert_array_equal(accepted.astype(bool),allowed)
    np.testing.assert_array_equal(fixed[live,t,0],base)
    np.testing.assert_array_equal(changed[live,t,0],np.where(allowed,candidate,base))
    equal = live[~allowed]
    np.testing.assert_array_equal(changed[equal],fixed[equal])


def replay(root,seed,pilot):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,STAGES)
    sensors = prior.part.read(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(phases.KEY)
    anchors = prior.part.read(prior.HERE/"decisions.csv").query("method=='table'").groupby(phases.KEY)
    for stage in STAGES:
        for world in WORLDS:
            day,member,code,mask,ref,neutral = frozen(root,seed,stage,world,sensors,anchors)
            np.testing.assert_array_equal(day,np.repeat(study.dates[stage],5))
            path = study.out/f"{stage}_{world}.npz"
            if path.exists():
                with np.load(path) as f:
                    for name,value in (("day",day),("member",member),("code",code),("mask",mask),("neutral",neutral)):
                        np.testing.assert_array_equal(value,f[name])
                    validate(f["fixed"],f["changed"],f["signals"],ref,code)
            else:
                fixed,signals = simulate(study,stage,world,code,mask,False)
                np.testing.assert_array_equal(fixed,ref)
                changed,repeat = simulate(study,stage,world,code,mask,True)
                np.testing.assert_array_equal(signals,repeat)
                validate(fixed,changed,signals,ref,code)
                pi.publish(path,day=day,member=member,code=code,mask=mask,fixed=fixed,changed=changed,
                           signals=signals,neutral=neutral)
            print(seed,stage,world,"verified",flush=True)
            if pilot:
                return


def report(root):
    tables = ([],[],[],[])
    records,controls,counts,checks = [],[],[],[]
    base = prior.part.read(prior.HERE/"metrics.csv").query("method=='table'").set_index([*phases.KEY,"end"])
    capacity.test_solver()
    for seed in range(10,15):
        for stage in STAGES:
            cells = {}
            for world in WORLDS:
                key = seed,stage,world
                path = root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz"
                checks.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root/PROJECT)}")
                with np.load(path) as f:
                    day,member,signals = f["day"],f["member"],f["signals"]
                    trace = np.stack((f["fixed"],f["changed"]))
                    neutral = f["neutral"]
                    live = f["code"]>0
                cells[world]=(day,member,trace,neutral,capacity.contributions(trace,neutral))
                for i in np.flatnonzero(live):
                    records.append(dict(zip(phases.KEY,key))|dict(day=day[i],member=member[i],**dict(zip(SIGNALS,signals[i]))))
                for name,tr in zip(("fixed","correct"),trace):
                    for end in phases.ENDS:
                        baseline = prior.integrate(neutral,end)
                        delta = prior.integrate(tr,end)-baseline
                        saving = -100*delta[0]/baseline[0]
                        if name=="fixed":
                            np.testing.assert_allclose(np.r_[delta,saving],base.loc[(*key,end),[*prior.COLS,"saving"]].to_numpy(float),rtol=0,atol=1e-8)
                        water = (delta[1:]<=np.array([0,0,.05])+1e-9).all()
                        controls.append(dict(zip(phases.KEY,key))|dict(method=name,end=end,saving=saving,
                                        half=water and saving>=.5-1e-9,**dict(zip(prior.COLS,delta))))
            key=dict(seed=seed,stage=stage)
            capacity.evaluate(cells,"calendar",key,tables)
            n,calendars,best=strength.enumerate_dates(cells)
            row=tables[0][-1]
            assert row["feasible"]==np.isfinite(best)
            if row["feasible"]:
                np.testing.assert_allclose(row["exact"],best,rtol=0,atol=1e-7)
            counts.append(key|dict(days=n,calendars=calendars,best=best if np.isfinite(best) else np.nan))
            capacity.evaluate(cells,"paired_member",key,tables)
            for world in WORLDS:
                capacity.evaluate({world:cells[world]},"free",key,tables)
    bounds = pd.DataFrame(tables[0])
    seeds=bounds.groupby(["seed","stage","mode"]).agg(half=("half","all"),water=("feasible","all"),
                                                        saving=("exact","min")).reset_index()
    seeds.loc[~seeds.water,"saving"]=np.nan
    pivot=seeds.pivot(index=["seed","stage"],columns="mode",values="saving").fillna(-np.inf)
    assert (pivot.calendar<=pivot.paired_member+1e-7).all() and (pivot.paired_member<=pivot.free+1e-7).all()
    for name,data in zip(("bounds","witness","metrics","minima","by_seed","signals","controls","calendars"),
                         (*tables,seeds,records,controls,counts)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(checks)+"\n")
    print(seeds.groupby(["seed","mode"]).half.all().groupby("mode").sum().to_string())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--seed",type=int,choices=range(10,15))
    mode.add_argument("--report",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    if args.pilot and args.seed is None:
        parser.error("--pilot requires --seed")
    if args.report:
        report(args.root)
    elif args.seed is not None:
        replay(args.root,args.seed,args.pilot)
    else:
        for seed in range(10,15):
            replay(args.root,seed,False)
        report(args.root)
