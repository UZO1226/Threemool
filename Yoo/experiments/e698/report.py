"""Score complete closed loops and characterize interventions using baseline alarms."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

from online import HERE, PROJECT, MODES
from verify_training import endpoints
from joint_four import ENDS, LIMIT, physical


def report(root):
    metrics, paths = [], []
    ref = pd.read_csv(HERE.parent / "e693/metrics.csv").query("mode=='request'").set_index(["seed","stage","world","end"])
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                with np.load(root/"e690_earlier_supply_pairs"/suffix) as old:
                    off = old["off"]
                with np.load(root/"e693_return_flow_limit"/suffix) as old:
                    anchor = old["request"]
                with np.load(root/"e696_water_recovery"/suffix) as old:
                    np.testing.assert_array_equal(old["free"],anchor)
                    dates, members = old["day"], old["member"]
                    alarms = old["free_meter"][:,:,1].astype(bool)
                    eligible = old["free_meter"][:,:,0].astype(bool)
                neutral = endpoints(off).mean(axis=0)
                anchor_cost = endpoints(anchor)
                with np.load(root/PROJECT/suffix) as out:
                    np.testing.assert_array_equal(out["day"],dates)
                    np.testing.assert_array_equal(out["member"],members)
                    for mode in ("anchor",*MODES):
                        trace = anchor if mode=="anchor" else out[mode]
                        costs = endpoints(trace)
                        delta = costs.mean(axis=0) - neutral
                        info = dict(seed=seed,stage=stage,world=world,mode=mode)
                        for j,end in enumerate(ENDS):
                            np.testing.assert_allclose(delta[j],(physical(trace,end)-physical(off,end)).mean(axis=0),atol=1e-8,rtol=0)
                            saving = -100*delta[j,0]/neutral[j,0]
                            nh,do,mean_nh = delta[j,1:]
                            passed = bool(saving>=.5-1e-9 and (delta[j,1:]<=LIMIT[1:]+1e-9).all())
                            if mode == "anchor":
                                r = ref.loc[seed,stage,world,end]
                                np.testing.assert_allclose([saving,nh,do,mean_nh],r[["saving","nh","do","mean_nh"]].to_numpy(float),atol=1e-8,rtol=0)
                                assert passed==r.passed
                            metrics.append(info|dict(end=end,saving=saving,nh=nh,do=do,mean_nh=mean_nh,passed=passed))
                        if mode=="anchor":
                            continue
                        meter = out[mode+"_meter"]
                        changed = meter[:,:,2].astype(bool)
                        first = changed.argmax(axis=1)
                        first_alarm = alarms.argmax(axis=1)
                        used = changed.any(axis=1)
                        observed_eligible = meter[:,:,0].astype(bool)
                        np.testing.assert_array_equal(observed_eligible,eligible & ~(np.cumsum(changed,axis=1)-changed>0))
                        diff = costs[:,-1] - anchor_cost[:,-1]
                        np.testing.assert_array_equal(diff[~used],0.)
                        for i in range(len(trace)):
                            t = int(first[i]) if used[i] else -1
                            alarm = int(first_alarm[i]) if alarms[i].any() else -1
                            paths.append(info|dict(day=dates[i],member=members[i],eligible=bool(eligible[i].any()),
                                t=t,alarm=alarm,direction=0 if t<0 else int(meter[i,t,1]),
                                air=diff[i,0],nh=diff[i,1],do=diff[i,2],mean_nh=diff[i,3]))
    m,p = pd.DataFrame(metrics),pd.DataFrame(paths)
    seeds = m.groupby(["mode","seed","stage"]).passed.all().unstack("stage")
    seeds["both"] = seeds.fit & seeds.check
    p["acted"] = p.t>=0
    p["baseline_alarm"] = p.alarm>=0
    p["within_hour_before_first"] = p.acted & p.baseline_alarm & (p.alarm-p.t).between(1,4)
    p["joint_vs_anchor"] = (p.air < -1e-9) & (p.nh<=0) & (p["do"]<=0)
    p["worse_water"] = (p.nh>0) | (p["do"]>0)
    use = p.groupby(["mode","stage","baseline_alarm"]).agg(paths=("day","size"),dates=("day","nunique"),
        eligible=("eligible","sum"),acted=("acted","sum"),timely=("within_hour_before_first","sum"),
        joint=("joint_vs_anchor","sum"),worse_water=("worse_water","sum"),
        mean_air_m3=("air","mean"),mean_nh_min=("nh","mean"),mean_do_min=("do","mean")).reset_index()
    perf = m.groupby(["mode","stage","end"]).agg(saving=("saving","mean"),nh=("nh","mean"),do=("do","mean"),
        passed=("passed","sum")).reset_index()
    for name,frame in (("metrics",m),("paths",p),("by_seed",seeds.reset_index()),("usage",use),("performance",perf)):
        frame.to_csv(HERE/f"{name}.csv",index=False)
    print(perf.to_string(index=False))
    print(use.to_string(index=False))
    print(seeds.groupby("mode").sum().to_string())


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
