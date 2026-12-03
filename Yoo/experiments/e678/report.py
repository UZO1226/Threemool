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
    logs,hashes = [],[]
    for (seed,world) in ((s,w) for s in range(10,15) for w in ("raw","refit")):
        rows = []
        for archive in sorted((source/f"s{seed}"/world).glob("batch_*.npz")):
            with np.load(archive) as f:
                day,member,code,width,eligible,paths = (f[k] for k in ("day","member","code","width","eligible","traces"))
            active = code>0
            np.testing.assert_array_equal(eligible,active & (width==0).all(axis=1))
            unique = np.zeros(len(day),int)
            for j,i in enumerate(np.flatnonzero(eligible)):
                fork = 16+6*((code[i]-1)//3)
                for path in paths[:,j]:
                    np.testing.assert_array_equal(path[:fork],paths[0,j,:fork])
                for k in (0,2):
                    np.testing.assert_array_equal(paths[k,j,:fork+1],paths[k+1,j,:fork+1])
                unique[i] = len(np.unique(paths[:,j].reshape(4,-1),axis=0))
            rows.append(pd.DataFrame(dict(day=day,member=member,code=code,eligible=eligible,unique=unique)))
            hashes.append(sha256(archive.read_bytes()).hexdigest()+"  "+str(archive.relative_to(source)))
        data = pd.concat(rows).sort_values(["day","member"])
        expected = calendar.query("seed==@seed").sort_values("day")
        np.testing.assert_array_equal(data.day,np.repeat(expected.day.to_numpy(),5))
        np.testing.assert_array_equal(data.code,np.repeat(expected.code.to_numpy(),5))
        np.testing.assert_array_equal(data.member,np.tile(np.arange(5),len(expected)))
        for d,g in data.groupby("day"):
            logs.append(dict(seed=seed,world=world,day=d,code=g.code.iloc[0],eligible=g.eligible.sum(),
                             responsive=(g.unique>1).sum(),four=(g.unique==4).sum()))
    df = pd.DataFrame(logs)
    df.to_csv(HERE/"days.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")
    print(df.groupby(["seed","world"])[["eligible","responsive","four"]].sum().to_string())


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
