"""Check the dated donor pool and integrate the chosen physical trajectories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from expanded import HERE,KEY,MODES,nearby,physical
from all_prefixes import sources,PROJECT,reached


def audit(root):
    b,cuts,menu = nearby.load(root)
    log = pd.read_csv(HERE/"decisions.csv",keep_default_na=False).set_index(KEY+["mode"])
    metric = pd.read_csv(HERE/"metrics.csv").set_index(nearby.policy.KEY+["mode","control","end"])
    history = pd.read_csv(HERE.parent/"e678/days.csv")
    extra = set(history.day)
    train = b.frame.query("stage=='fit' and active")
    allowed = {}
    for w,g in history.query("eligible>0").groupby("world"):
        allowed[w] = set(g.day) | set(train[train.world==w].day)
    counts,contributions = [],[]
    inputs = reached.logs()
    for key,rows in b.frame.groupby(nearby.policy.KEY).indices.items():
        day,members,code,_,off,release,_ = sources(root,key,inputs)
        ids = pd.MultiIndex.from_frame(b.frame.iloc[rows][KEY])
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            paths = np.stack([release,f["traces"]],axis=1).reshape(12,*off.shape)
        with np.load(root/"e416_four_flow_choices"/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            widths = f["actions"][:2,:,[0,1]]
            same_prefix = (code>0) & (widths[:,:,0]==widths[:,:,1]).all(axis=0)
        orig = log.xs("original",level="mode").loc[ids]
        local = np.arange(len(rows))
        for mode in MODES:
            selected = log.xs(mode,level="mode").loc[ids]
            arms = selected.arm.to_numpy()
            experts = selected.expert.to_numpy()
            np.testing.assert_array_equal(arms,menu[rows,experts])
            visited = []
            for r in selected.itertuples():
                dates = set()
                for w,donors in (("raw",r.raw_dates),("refit",r.refit_dates)):
                    group = set(donors.split("|")) if donors else set()
                    assert group <= allowed[w]
                    assert all(np.datetime64(d)+1<np.datetime64(r.cutoff) for d in group)
                    dates |= group & extra
                visited.append(len(dates)>0)
            if mode=="original":
                assert not any(visited)
            outcome = paths[arms,local]
            old_path = paths[orig.arm.to_numpy(),local]
            changed = (old_path!=outcome).any(axis=(1,2))
            counts.append(dict(zip(nearby.policy.KEY,key))|dict(mode=mode,active=selected.active.sum(),
                          extra_used=sum(visited),expert_changed=sum(orig.expert.to_numpy()!=experts),
                          arm_changed=sum(orig.arm.to_numpy()!=arms),path_changed=changed.sum(),
                          native_unique=same_prefix.sum(),unique_used=(same_prefix & visited).sum(),
                          unique_path_changed=(same_prefix & changed).sum()))
            for end in nearby.ENDS:
                neutral = physical(off,end).mean(axis=0)
                if mode!="original":
                    change = physical(outcome,end)-physical(old_path,end)
                    parts = []
                    for label,subset in (("same",same_prefix),("other",~same_prefix)):
                        piece = change[subset].sum(axis=0)/len(rows)
                        parts.append(piece)
                        contributions.append(dict(zip(nearby.policy.KEY,key))|dict(mode=mode,end=end,
                            subset=label,rows=int(subset.sum()),saving_change=-100*piece[0]/neutral[0])
                            |dict(zip(nearby.FIELDS,piece)))
                    actual = metric.loc[(*key,mode,"policy",end)]
                    origin = metric.loc[(*key,"original","policy",end)]
                    np.testing.assert_allclose(np.sum(parts,axis=0),
                        (actual[list(nearby.FIELDS)]-origin[list(nearby.FIELDS)]).to_numpy(float),atol=1e-7,rtol=0)
                expected = np.zeros(4)
                all_cost = physical(paths,end)
                for d in np.unique(day):
                    r = np.flatnonzero(day==d)
                    for expert in experts[r]:
                        expected += all_cost[menu[rows[r],expert],r].mean(axis=0)/len(rows)
                for control,v in (("policy",physical(outcome,end).mean(axis=0)),("matched",expected)):
                    diff = v-neutral
                    saving = -100*diff[0]/neutral[0]
                    rec = metric.loc[(*key,mode,control,end)]
                    np.testing.assert_allclose(rec[[*nearby.FIELDS,"saving"]].to_numpy(float),np.r_[diff,saving],atol=1e-7,rtol=0)
                    assert rec.half==((saving>=.5-1e-9) and (diff[1:]<=nearby.policy.LIMIT[1:]+1e-9).all())
    count = pd.DataFrame(counts)
    count.to_csv(HERE/"support.csv",index=False)
    pd.DataFrame(contributions).to_csv(HERE/"support_changes.csv",index=False)
    print(count.groupby(["mode","stage"])[["active","extra_used","expert_changed","arm_changed","path_changed"]].sum().to_string())
    print(len(metric),"physical endpoints verified",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    audit(p.parse_args().root)
