"""Summarize the complete collection by independent calendar day and simulator."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def summarize(root):
    source = root/"e678_unique_prefix_donors"
    calendar = pd.read_csv(HERE.parent/"e677/calendar.csv")
    logs,hashes,eligible_members = [],[],[]
    for (seed,world) in ((s,w) for s in range(10,15) for w in ("raw","refit")):
        rows = []
        for archive in sorted((source/f"s{seed}"/world).glob("batch_*.npz")):
            with np.load(archive) as f:
                day,member,code,width,eligible,paths = (f[k] for k in ("day","member","code","width","eligible","traces"))
            active = code>0
            np.testing.assert_array_equal(eligible,active & (width==0).all(axis=1))
            unique = np.zeros(len(day),int)
            changed60 = np.zeros(len(day),bool)
            changed75 = np.zeros(len(day),bool)
            for j,i in enumerate(np.flatnonzero(eligible)):
                fork = 16+6*((code[i]-1)//3)
                for path in paths[:,j]:
                    np.testing.assert_array_equal(path[:fork],paths[0,j,:fork])
                for k in (0,2):
                    np.testing.assert_array_equal(paths[k,j,:fork+1],paths[k+1,j,:fork+1])
                block = paths[:,j]
                unique[i] = len(np.unique(block.reshape(4,-1),axis=0))
                changed60[i] = block[2,fork,0] != block[0,fork,0]
                changed75[i] = not np.array_equal(block[::2],block[1::2])
                if not changed60[i]:
                    np.testing.assert_array_equal(block[:2],block[2:])
                assert (unique[i]>1)==(changed60[i] or changed75[i])
                eligible_members.append(dict(seed=seed,world=world,day=day[i],member=member[i],
                                             at60=changed60[i],at75=changed75[i],unique=unique[i]))
            rows.append(pd.DataFrame(dict(day=day,member=member,code=code,eligible=eligible,unique=unique,
                                          at60=changed60,at75=changed75,multiple30=active & (width[:,0]>0),
                                          multiple45=active & (width[:,0]==0) & (width[:,1]>0))))
            hashes.append(sha256(archive.read_bytes()).hexdigest()+"  "+str(archive.relative_to(source)))
        data = pd.concat(rows).sort_values(["day","member"])
        expected = calendar.query("seed==@seed").sort_values("day")
        np.testing.assert_array_equal(data.day,np.repeat(expected.day.to_numpy(),5))
        np.testing.assert_array_equal(data.code,np.repeat(expected.code.to_numpy(),5))
        np.testing.assert_array_equal(data.member,np.tile(np.arange(5),len(expected)))
        for d,g in data.groupby("day"):
            assert (g.eligible.astype(int)+g.multiple30+g.multiple45).eq(g.code.gt(0).astype(int)).all()
            logs.append(dict(seed=seed,world=world,day=d,code=g.code.iloc[0],eligible=g.eligible.sum(),
                             multiple30=g.multiple30.sum(),multiple45=g.multiple45.sum(),at60=g.at60.sum(),at75=g.at75.sum(),
                             responsive=(g.unique>1).sum(),four=(g.unique==4).sum()))
    df = pd.DataFrame(logs)
    df.to_csv(HERE/"days.csv",index=False)
    e = pd.DataFrame(eligible_members)
    assert not e.duplicated(["seed","world","day","member"]).any()
    e.to_csv(HERE/"members.csv",index=False)
    matches = []
    for seed in range(10,15):
        for label,rows in (("eligible",e),("responsive",e[e.unique>1])):
            worlds = [rows[(rows.seed==seed)&(rows.world==w)] for w in ("raw","refit")]
            left,right = (set(g.day) for g in worlds)
            shared = worlds[0].merge(worlds[1],on=["day","member"],validate="one_to_one")
            matches.append(dict(seed=seed,subset=label,raw_dates=len(left),refit_dates=len(right),
                                either=len(left|right),both=len(left&right),paired_members=len(shared),
                                paired_dates=shared.day.nunique()))
    pd.DataFrame(matches).to_csv(HERE/"paired_dates.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")
    print(df.groupby(["seed","world"])[["eligible","responsive","four"]].sum().to_string())


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
