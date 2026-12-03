"""Reintegrate all audited suffix differences from the original simulation branches."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e500"))
from verify import verify, integrate

PROJECT="e520_suffix_cost_contrasts"
METHODS=("baseline","mean_do","sensor_do","joint","anticipate")
METRICS=("air","nh","do","mean_nh")



def six_conditions(metrics):
    keys=["seed","world"]
    old=pd.read_csv(HERE.parent/"e325"/"physical.csv")
    old=old.query("stage=='fit' and horizon=='total' and method=='interleaved' and saving_pct<0 and nh>0")
    old=old[keys+["saving_pct","nh"]].rename(columns={"saving_pct":"prior_pct","nh":"prior_nh"})
    registered=pd.read_csv(HERE.parent/"e330"/"six_conditions.csv")[old.columns]
    np.testing.assert_array_equal(old[keys].to_numpy(),registered[keys].to_numpy())
    np.testing.assert_allclose(old[["prior_pct","prior_nh"]],registered[["prior_pct","prior_nh"]],atol=1e-8)
    table=old.merge(metrics.query("stage=='fit' and end==120"),on=keys,validate="one_to_many")
    table["recovered_air_nh"]=(table.saving_pct>1e-9)&(table.nh<=1e-9)
    return table[keys+["method","prior_pct","prior_nh","saving_pct","nh","do","mean_nh","recovered_air_nh","half"]]


def do_opportunities(root,seed):
    src=root/PROJECT/f"s{seed}"
    pairs=pd.read_csv(src/"pairs.csv")
    metrics=pd.read_csv(src/"metrics.csv").set_index(["stage","world","method","end"])
    out=[]
    for (stage,world,method,end),g in pairs[pairs.method!="anticipate"].groupby(["stage","world","method","end"]):
        ids=["day","member"]
        beneficial=g["do"] < -1e-9
        selected=g["chosen"]==g["mask"]
        scored=g.assign(best=g["do"].clip(upper=0),actual=beneficial,
                        detected=beneficial & (g.pred_do < -1e-9),used=beneficial & selected)
        events=scored.groupby(ids).agg(best=("best","min"),actual=("actual","any"),
                                      detected=("detected","any"),used=("used","any"))
        with np.load(src/f"{stage}_{world}_baseline.npz") as f:
            n=len(f["day"])
        current=metrics.loc[stage,world,method,end]["do"]
        base=metrics.loc[stage,world,"baseline",end]["do"]
        floor=base+events.best.sum()/n
        assert floor <= current+1e-8
        out.append(dict(seed=seed,stage=stage,world=world,method=method,end=end,total=n,
                        can_improve=int(events.actual.sum()),detected=int(events.detected.sum()),
                        used=int(events.used.sum()),base_do=base,actual_do=current,best_do_only=floor))
    return pd.DataFrame(out)

def audit(root,seed):
    folder=f"s{seed}"
    src=root/PROJECT/folder
    log=pd.read_csv(src/"decisions.csv")
    paired=pd.read_csv(src/"pairs.csv")
    stats=[]
    for (stage,world),decisions in log.groupby(["stage","world"]):
        name=f"{stage}_{world}"
        with np.load(root/"e416_four_flow_choices"/folder/f"{name}.npz") as f:
            day,member,code,paths=(f[k] for k in ("day","member","code","paths"))
        idx=np.arange(len(day))
        active=idx[code>0]
        keys=list(zip(day[active],member[active]))
        with np.load(root/"e516_feasible_continuations"/folder/f"{name}_flex.npz") as ref:
            original=ref["mask"]
            np.testing.assert_array_equal(paths[original,idx],ref["trace"])
        base_log=decisions.query("method=='baseline'").set_index(["day","member"]).loc[keys]
        # Independent physical integrals for each candidate on each recipient, shared across methods.
        physical=np.array([[[integrate(tr[None],end) for end in (95,120)] for tr in mask] for mask in paths])
        source=paired.query("stage==@stage and world==@world")
        base_pairs=source.query("method=='baseline'").set_index(["day","member","mask","end"]).sort_index()
        for method in METHODS:
            current=decisions.query("method==@method").set_index(["day","member"]).loc[keys]
            records=source.query("method==@method").set_index(["day","member","mask","end"]).sort_index()
            assert records.index.is_unique
            if method!="anticipate":
                for col in ("at45","second_flow","nh_change","do_change"):
                    np.testing.assert_array_equal(current[col],base_log[col])
                np.testing.assert_array_equal(records.index,base_pairs.index)
                np.testing.assert_array_equal(records[["anchor",*METRICS]],base_pairs[["anchor",*METRICS]])
                if method in ("mean_do","sensor_do"):
                    cols=["pred_air","pred_nh","pred_mean_nh"]
                    np.testing.assert_array_equal(records[cols],base_pairs[cols])
            picks=original.copy()
            picks[active]=current.chosen
            with np.load(src/f"{name}_{method}.npz") as f:
                np.testing.assert_array_equal(f["mask"],picks)
                np.testing.assert_array_equal(f["trace"],paths[picks,idx])
            if method=="baseline":
                np.testing.assert_array_equal(picks,original)
            keyset=set(records.index)
            for r,(_,d) in zip(active,current.iterrows()):
                m=int(d.chosen)
                assert (m ^ int(d.parent)).bit_count()<=2 and m.bit_count()<=3
                np.testing.assert_array_equal(paths[m,r,:int(d.step60)],paths[int(d.at45),r,:int(d.step60)])
                if not d.neighbors:
                    assert m==d.original
                    continue
                alternatives=[a for a in range(16) if a%4==m%4 and a.bit_count()<=3 and (a^int(d.parent)).bit_count()<=2]
                if len(alternatives)<=1:
                    continue
                group=records.loc[(day[r],member[r])]
                anchor=group.anchor.unique().item()
                assert anchor in alternatives and (group.chosen==m).all()
                if method!="anticipate":
                    assert anchor==original[r]
                for a in alternatives:
                    if a==anchor:
                        continue
                    for ei,end in enumerate((95,120)):
                        keyset.remove((day[r],member[r],a,end))
                        val=group.loc[a,end][list(METRICS)].to_numpy(float)
                        np.testing.assert_allclose(val,physical[a,r,ei]-physical[anchor,r,ei],rtol=0,atol=1e-8)
            assert not keyset
            for ei,end in enumerate((95,120)):
                diff=(physical[picks,idx,ei]-physical[original,idx,ei]).mean(0)
                stats.append(dict(seed=seed,stage=stage,world=world,method=method,end=end,
                                  commands=int((picks!=original).sum()),
                                  paths=int((paths[picks,idx]!=paths[original,idx]).any(axis=(1,2)).sum()),
                                  **dict(zip(METRICS,diff))))
    print(seed,"both endpoints, equal prefixes and all alternative suffix costs verified",flush=True)
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.seed is None:
        verify(a.root,HERE,PROJECT,METHODS,tuple(("baseline",m) for m in METHODS[1:]))
    stats=[]
    for s in ([a.seed] if a.seed is not None else range(10,15)):
        stats.extend(audit(a.root,s))
    if a.seed is None:
        pd.DataFrame(stats).to_csv(HERE/"changes.csv",index=False)
        six_conditions(pd.read_csv(HERE/"metrics.csv")).to_csv(HERE/"six_conditions.csv",index=False)
        pd.concat([do_opportunities(a.root,s) for s in range(10,15)]).to_csv(HERE/"do_opportunities.csv",index=False)
