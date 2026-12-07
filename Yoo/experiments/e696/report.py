"""Score every closed loop and compare the first risk intervention at identical reached states."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from water_reserve import COLUMNS,HERE,LIMITS,MODES,PROJECT,Path
from joint_four import ENDS,LIMIT,physical
from verify_training import endpoints


def report(root,pilot):
    old = pd.read_csv(HERE.parent/"e693/metrics.csv").query("mode=='request'").set_index(["seed","stage","world","end"])
    six_keys = pd.read_csv(HERE.parent/"e330/six_conditions.csv").set_index(["seed","world"])
    records,uses,pairs,six = [],[],[],[]
    for seed in ([11] if pilot else range(10,15)):
        for stage in (["fit"] if pilot else ("fit","check")):
            for world in ("raw","refit"):
                suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                with np.load(root/"e690_earlier_supply_pairs"/suffix) as f:
                    off = f["off"]
                with np.load(root/"e693_return_flow_limit"/suffix) as f:
                    anchor = f["request"]
                    anchor_meter = f["request_meter"]
                neutral = endpoints(off).mean(axis=0)
                with np.load(root/PROJECT/suffix) as f:
                    np.testing.assert_array_equal(f["columns"],COLUMNS)
                    for mode in ("anchor",*MODES):
                        trace = anchor if mode=="anchor" else f[mode]
                        info = dict(seed=seed,stage=stage,world=world,mode=mode)
                        for j,end in enumerate(ENDS):
                            change = endpoints(trace).mean(axis=0)[j]-neutral[j]
                            np.testing.assert_allclose(change,(physical(trace,end)-physical(off,end)).mean(axis=0),atol=1e-8,rtol=0)
                            pct = -100*change[0]/neutral[j,0]
                            original = old.loc[seed,stage,world,end]
                            passed = pct>=.5-1e-9 and (change[1:]<=LIMIT[1:]+1e-9).all()
                            if mode=="anchor":
                                np.testing.assert_allclose([pct,*change[1:]],[original.saving,original.nh,original["do"],original.mean_nh],
                                                           atol=1e-8,rtol=0)
                                assert passed==original.passed
                            result = info|dict(end=end,saving=pct,nh=change[1],do=change[2],mean_nh=change[3],passed=passed,
                                               air_change_vs_anchor=change[0]+neutral[j,0]*original.saving/100)
                            records.append(result)
                            if (seed,world) in six_keys.index and stage=="fit" and end==120:
                                six.append(result|dict(repaired=pct>1e-9 and change[1]<=1e-9))
                        if mode=="anchor":
                            continue
                        d = dict(zip(COLUMNS,np.moveaxis(f[mode+"_meter"],-1,0)))
                        changed = d["eligible"].astype(bool)&(d["air"]!=d["base"])
                        delta = (d["air"]-d["base"])*changed/4
                        credit = np.maximum(anchor_meter[:,:,1]-anchor_meter[:,:,5],0)*anchor_meter[:,:,2]/4
                        np.testing.assert_allclose(d["credit"],credit.cumsum(axis=1),atol=1e-8,rtol=0)
                        offered = d["up_offer"].astype(bool)|d["down_offer"].astype(bool)
                        improving = d["up_improves"].astype(bool)|d["down_improves"].astype(bool)
                        np.testing.assert_array_equal(improving,changed)
                        assert not (offered & ~d["risk"].astype(bool)).any()
                        np.testing.assert_array_equal(np.any(trace!=anchor,axis=(1,2)),changed.any(axis=1))
                        uses.append(info|dict(any_offer=int(offered.sum()),any_improves=int(improving.sum()),eligible=int(d["eligible"].sum()),risk=int(d["risk"].sum()),
                            up_offer=int(d["up_offer"].sum()),down_offer=int(d["down_offer"].sum()),
                            up_improves=int(d["up_improves"].sum()),down_improves=int(d["down_improves"].sum()),
                            up=int((delta>0).sum()),down=int((delta<0).sum()),changed_paths=int(changed.any(axis=1).sum()),
                            funded_m3=credit.sum(),spent_m3=delta.clip(min=0).sum(),cut_m3=-delta.clip(max=0).sum()))
                        for i in np.flatnonzero(changed.any(axis=1)):
                            t = np.flatnonzero(changed[i])[0]
                            np.testing.assert_array_equal(trace[i,:t],anchor[i,:t])
                            base = anchor[i,t,1:]
                            new = trace[i,t,1:]
                            p,q = np.maximum(base/LIMITS-1,0),np.maximum(new/LIMITS-1,0)
                            pairs.append(info|dict(day=f["day"][i],member=int(f["member"][i]),t=t,volume=delta[i,t],
                                predicted_nh_before=d["base_nh"][i,t],predicted_do_before=d["base_do"][i,t],
                                predicted_nh_after=d["next_nh"][i,t],predicted_do_after=d["next_do"][i,t],
                                real_nh_before=base[0],real_do_before=base[1],real_nh_after=new[0],real_do_after=new[1],
                                real_better=bool((q<=p).all() and (q<p).any()),real_worse=bool((q>p).any()),
                                breaches_change=int((q>0).sum()-(p>0).sum())))
    costs = pd.DataFrame(records)
    if pilot:
        print(pd.DataFrame(uses)[["world","mode","risk","up","down"]].to_string(index=False))
        return
    seeds = costs.groupby(["mode","seed","stage"]).passed.all().unstack("stage")
    seeds["both"] = seeds.fit&seeds.check
    print(seeds.groupby("mode").sum().to_string())
    first_fields = ["seed","stage","world","mode","day","member","t","volume",
                    "predicted_nh_before","predicted_do_before","predicted_nh_after","predicted_do_after",
                    "real_nh_before","real_do_before","real_nh_after","real_do_after",
                    "real_better","real_worse","breaches_change"]
    for name,frame in (("metrics",costs),("usage",pd.DataFrame(uses)),("by_seed",seeds.reset_index()),
                       ("first_effect",pd.DataFrame(pairs,columns=first_fields)),("six_conditions",pd.DataFrame(six))):
        frame.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    report(args.root,args.pilot)
