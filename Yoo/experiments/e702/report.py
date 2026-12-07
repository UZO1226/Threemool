"""Score the same-supply intervention separately from the feedback-controlled intervention."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from spatial import HERE, PROJECT
from verify_training import endpoints
from joint_four import ENDS,physical


def report(root):
    for mode,folder in (("matched",HERE),("live",HERE.parent/"e703")):
        metrics,engagement,episodes,first_effects = [],[],[],[]
        for seed in range(10,15):
            for stage in ("fit","check"):
                for world in ("raw","refit"):
                    suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                    with np.load(root/PROJECT/suffix) as f:
                        base,alt = f["base"],f[mode]
                        meter = f[mode+"_meter"]
                        day,member = f["day"],f["member"]
                        dz = meter[:,:,3:]-f["base_meter"][:,:,3:]
                        if mode=="live":
                            active = meter[:,:,1].astype(bool)
                            first_rows = np.flatnonzero(active.any(axis=1))
                            first_t = active.argmax(axis=1)[first_rows]
                            np.testing.assert_array_equal(alt[first_rows,first_t],f["matched"][first_rows,first_t])
                            np.testing.assert_array_equal(meter[first_rows,first_t,3:],f["matched_meter"][first_rows,first_t,3:])
                    ctrl,compare = endpoints(alt),endpoints(base)
                    acted = meter[:,:,1].astype(bool)
                    used = acted.any(axis=1)
                    delta = ctrl-compare
                    np.testing.assert_array_equal(delta[~used],0)
                    np.testing.assert_array_equal(dz[~used],0)
                    if mode=="matched":
                        np.testing.assert_array_equal(delta[:,:,0],0)
                    info = dict(seed=seed,stage=stage,world=world)
                    engagement.append(info|dict(paths=len(day),used_paths=int(used.sum()),eligible=int(meter[:,:,0].sum()),
                        transfers=int(acted.sum()),dates=int(len(set(day[used]))),calendar_dates=len(set(day)),
                        prescribed_disagrees=int(meter[:,:,2].sum()),moved_m3=float((alt[:,:,0]*acted).sum()*.01/4)))
                    for i in np.flatnonzero(used):
                        t = int(acted[i].argmax())
                        assert base[i,t,0] == alt[i,t,0]
                        first_effects.append(info|dict(day=day[i],member=member[i],t=t,air=base[i,t,0],
                            nh=alt[i,t,1]-base[i,t,1],max_do=alt[i,t,2]-base[i,t,2],
                            do1=dz[i,t,0],do2=dz[i,t,1],do3=dz[i,t,2]))
                    for k,end in enumerate(ENDS):
                        diff = delta[:,k].mean(axis=0)
                        np.testing.assert_allclose(diff,(physical(alt,end)-physical(base,end)).mean(axis=0),atol=1e-8,rtol=0)
                        air,nh,do,avg = diff
                        saved = -100*air/compare[:,k,0].mean()
                        water = nh<=1e-9 and do<=1e-9 and avg<=.05+1e-9
                        ok = (water and (end!=120 or nh< -1e-9 or do< -1e-9)) if mode=="matched" else (water and saved>=.5-1e-9)
                        metrics.append(info|dict(end=end,baseline_air=compare[:,k,0].mean(),delta_air=air,saving=saved,
                            nh=nh,do=do,mean_nh=avg,do1=dz[:,:end,0].mean(),do2=dz[:,:end,1].mean(),
                            do3=dz[:,:end,2].mean(),passed=ok))
                    for i,(nh,do,avg) in enumerate(delta[:,1,1:]):
                        episodes.append(info|dict(day=day[i],member=member[i],used=bool(used[i]),
                            transfers=int(acted[i].sum()),air=delta[i,1,0],nh=nh,do=do,mean_nh=avg))
        m,p,u=pd.DataFrame(metrics),pd.DataFrame(episodes),pd.DataFrame(engagement)
        flags=m.groupby(["seed","stage"]).passed.all().unstack("stage")
        flags["both"]=flags.fit & flags.check
        for name,data in (("metrics",m),("by_seed",flags.reset_index()),("paths",p),("usage",u),("first_effects",pd.DataFrame(first_effects))):
            data.to_csv(folder/f"{name}.csv",index=False)
        print(mode,"same seeds",int(flags.both.sum()),"totals",u[["transfers","used_paths","eligible","prescribed_disagrees"]].sum().to_dict())
        print(m.query("end==120").groupby(["stage","world"])[["delta_air","saving","nh","do","mean_nh","passed"]].mean())
        print("changed dates",p[p.used].day.nunique(),"changed paths with 30h water improvement",
              int(((p.nh<=0)&(p["do"]<=0)&((p.nh<0)|(p["do"]<0))).sum()))
if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
