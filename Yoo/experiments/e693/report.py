"""Compare actual closed-loop supply and water quality with the matched untreated return."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from handback import HERE,PROJECT,MODES,Path,pi
from joint_four import ENDS,LIMIT,physical
from verify_training import endpoints


def run(root,pilot):
    old_results = pd.read_csv(HERE.parent/"e691/metrics.csv").query("mode=='joint'").set_index(["seed","stage","world","end"])
    old_six = pd.read_csv(HERE.parent/"e330/six_conditions.csv").set_index(["seed","world"])
    metrics,uses,six,changed = [],[],[],[]
    for seed in ([11] if pilot else range(10,15)):
        for stage in (["fit"] if pilot else ("fit","check")):
            for world in ("raw","refit"):
                skey = seed,stage,world
                suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                with np.load(root/"e690_earlier_supply_pairs"/suffix) as old:
                    off,code,day = old["off"],old["code"],old["day"]
                with np.load(root/"e691_joint_supply_policy"/suffix) as ref:
                    baseline = ref["joint"]
                with np.load(root/PROJECT/suffix) as f:
                    np.testing.assert_array_equal(code,f["code"])
                    np.testing.assert_array_equal(day,f["day"])
                    base_end = endpoints(off).mean(axis=0)
                    for mode in ("original",*MODES):
                        trace = baseline if mode=="original" else f[mode]
                        endpoint = endpoints(trace).mean(axis=0)
                        net = endpoint-base_end
                        for j,end in enumerate(ENDS):
                            v = (physical(trace,end)-physical(off,end)).mean(axis=0)
                            np.testing.assert_allclose(v,net[j],atol=1e-8,rtol=0)
                            saving = -100*v[0]/base_end[j,0]
                            passed = saving>=.5-1e-9 and (v[1:]<=LIMIT[1:]+1e-9).all()
                            info = dict(seed=seed,stage=stage,world=world,mode=mode,end=end,saving=saving,
                                        nh=v[1],do=v[2],mean_nh=v[3],passed=passed)
                            orig = old_results.loc[(*skey,end)]
                            if mode=="original":
                                np.testing.assert_allclose([saving,*v[1:]],[orig.saving,orig.nh,orig["do"],orig.mean_nh],
                                                           atol=1e-8,rtol=0)
                                assert orig.passed==passed
                            metrics.append(info|dict(change_pct_points=saving-orig.saving))
                            if (seed,world) in old_six.index and stage=="fit" and end==120:
                                six.append(info|dict(repaired=saving>1e-9 and v[1]<=1e-9))
                        if mode!="original":
                            _,base,eligible,amount,_,actual = f[mode+"_meter"].transpose(2,0,1)
                            mask = eligible.astype(bool)
                            changed_here = mask&(actual<base)
                            assert (base[changed_here]-actual[changed_here]<=pi.LIMIT).all()
                            uses.append(dict(seed=seed,stage=stage,world=world,mode=mode,
                                eligible=int(mask.sum()),requested=int((amount>0).sum()),accepted=int(changed_here.sum()),
                                changed_paths=int(changed_here.any(axis=1).sum()),vol_m3=float(((base-actual)*mask).sum()/4)))
                    for other in ("delivered","fixed"):
                        a,b = f["request"],f[other]
                        d = (a!=b).any(axis=(1,2))
                        changed.append(dict(seed=seed,stage=stage,world=world,other=other,different=int(d.sum()),
                                            active=int((code>0).sum())))
    m = pd.DataFrame(metrics)
    if pilot:
        print(m.query("end==120")[["world","mode","saving","nh","do","passed"]].to_string(index=False))
        return
    seeds = m.groupby(["mode","seed","stage"]).passed.all().unstack("stage")
    seeds["both"] = seeds.fit&seeds.check
    print(seeds.groupby("mode").sum().to_string())
    for name,data in (("metrics",m),("by_seed",seeds.reset_index()),("usage",pd.DataFrame(uses)),
                      ("six_conditions",pd.DataFrame(six)),("different",pd.DataFrame(changed))):
        data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    run(a.root,a.pilot)
