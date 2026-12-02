"""Verify physical gains and compare same-state command savings with closed-loop returns."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ARMS=("water","tolerance","strict","minimum")


def physical(trace,end):
    a,n,d=(trace[k][:,:end] for k in ("air","nh4","max_do"))
    return np.array([a.sum()*.25/len(a),(n>4).sum()*15/len(a),(d>2).sum()*15/len(a),n.mean()])


def alternatives(data):
    active=data["choice"]>=0
    opts=data["options"][active]
    n=data["pred_nh"][active]
    d=data["pred_do"][active]
    i=np.arange(len(opts))
    ref=np.lexsort((opts[:,:,2],opts[:,:,0]),axis=1)[:,0]
    av=opts[i,ref,2]
    for arm in ARMS:
        if arm=="water":
            pick=ref
        else:
            eligible=np.ones(n.shape,bool)
            if arm!="minimum":
                eligible=(n<=n[i,ref,None]+(.05 if arm=="tolerance" else 0.))
                eligible &= ((n<=4.) | (n[i,ref,None]>4.)) & ((d<=2.) | (d[i,ref,None]>2.))
            effective=np.where(eligible,opts[:,:,2],np.inf)
            pick=np.lexsort((opts[:,:,0],effective),axis=1)[:,0]
        removed=av-opts[i,pick,2]
        assert (removed>=0).all()
        predicted_extra=n[i,pick]-n[i,ref]
        yield arm, pick, dict(decisions=len(ref),changed=int((removed>0).sum()),
                              immediate_m3=removed.sum()*.25/len(data["code"]),
                              extra_nh_alerts=int(((n[i,pick]>4)&(n[i,ref]<=4)).sum()),
                              extra_do_alerts=int(((d[i,pick]>2)&(d[i,ref]<=2)).sum()),
                              max_predicted_nh_increase=predicted_extra.max(initial=0.))


def summarize(root):
    rows,activity,opportunities=[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"neutral.npz") as f:
                    baseline=dict(f)
                key=dict(seed=seed,stage=stage,world=world)
                for arm in ARMS:
                    with np.load(root/"e338_least_air"/cell/(arm+".npz")) as f:
                        data=dict(f)
                    for k in ("day","member"):
                        np.testing.assert_array_equal(data[k],baseline[k])
                    for h,e in (("day",95),("total",120)):
                        b=physical(baseline,e)
                        delta=physical(data,e)-b
                        pct=-100*delta[0]/b[0]
                        safe=(delta[1:]<=[0.,0.,.05]).all()
                        rows.append(dict(**key,arm=arm,horizon=h,air=delta[0],nh=delta[1],do=delta[2],
                                         mean_nh4=delta[3],saving_pct=pct,positive=safe and pct>0,half=safe and pct>=.5))
                    ends=np.where(data["code"]>0,6*((data["code"]-1)//3)+12,120)
                    prefix=np.arange(120)<ends[:,None]
                    difference=data["air"]-baseline["air"]
                    early=(prefix*difference).sum()*.25/len(ends)
                    late=(~prefix*difference).sum()*.25/len(ends)
                    np.testing.assert_allclose(early+late,rows[-1]["air"],atol=1e-8,rtol=0)
                    for name,pick,values in alternatives(data):
                        if arm=="water":
                            opportunities.append(dict(**key,alternative=name,**values))
                        if name==arm:
                            np.testing.assert_array_equal(pick,data["choice"][data["choice"]>=0])
                            activity.append(dict(**key,arm=arm,prefix_air=early,post_air=late,
                                                 prefix_pct=-100*early/b[0],**values))
    scores=pd.DataFrame(rows)
    prior=pd.read_csv(HERE.parent/"e337/metrics.csv").query("arm=='water'")
    keys=["seed","stage","world","horizon"]
    duplicate=scores.query("arm=='water'").merge(prior,on=keys,validate="one_to_one")
    for k in ("air","nh","do","mean_nh4","saving_pct"):
        np.testing.assert_allclose(duplicate[k+"_x"],duplicate[k+"_y"],rtol=0,atol=1e-8)
    scores.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(activity).to_csv(HERE/"delivery.csv",index=False)
    pd.DataFrame(opportunities).to_csv(HERE/"same_state.csv",index=False)
    verdict=scores.groupby(["arm","seed","stage"])[["positive","half"]].all()
    both=verdict.groupby(["arm","seed"]).all().add_suffix("_both")
    verdict.join(both).to_csv(HERE/"by_seed.csv")
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    subset=scores.query("stage=='fit' and horizon=='total'").merge(six,on=["seed","world"])
    subset.to_csv(HERE/"six_conditions.csv",index=False)
    print(scores.groupby(["arm","horizon"])[["positive","half"]].sum().to_string())
    print(both.groupby(level=0).sum().to_string())
    print(subset.groupby("arm").positive.sum().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
