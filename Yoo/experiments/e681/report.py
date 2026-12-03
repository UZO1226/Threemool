"""Summarize paired deliveries using one date per seed, world and fixed continuation."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e681.collect import HERE,PROJECT,verify
from e681.audit_pairs import count as audit_pairs


def totals(x,end):
    air,nh,oxygen = np.moveaxis(x[...,:end,:],-1,0)
    return np.stack((air.sum(axis=-1)/4,(nh>4).sum(axis=-1)*15,(oxygen>2).sum(axis=-1)*15,
                     nh.mean(axis=-1)),axis=-1)


def summarize(root):
    authority,paired,hashes = [],[],[]
    receipts = pd.read_csv(HERE.parent/"e678/days.csv")
    for (seed,world),calendar in receipts.groupby(["seed","world"]):
        parent = root/"e678_unique_prefix_donors"/f"s{seed}"/world
        target = root/PROJECT/f"s{seed}"/world
        seen = set()
        for ref_path in sorted(parent.glob("batch_*.npz")):
            with np.load(ref_path) as f:
                ref = {k:f[k] for k in f.files}
            file = target/ref_path.name
            with np.load(file) as f:
                ds,member,code,paths = (f[k] for k in ("day","member","code","paths"))
                sim = int(f["rounds"])
            active = ref["code"]>0
            np.testing.assert_array_equal(ds,ref["day"][active])
            np.testing.assert_array_equal(member,ref["member"][active])
            verify(paths,code,ref)
            hashes.append(sha256(file.read_bytes()).hexdigest()+"  "+str(file.relative_to(root/PROJECT)))
            if not len(ds):
                continue
            rr = np.arange(len(ds))
            fork = 14+6*((code-1)//3)
            first = paths[12,rr,fork,0]!=paths[0,rr,fork,0]
            middle = np.zeros(len(ds),bool)
            distinct45 = middle.copy()
            distinct60 = middle.copy()
            for h in (0,12):
                low,high,mid = (paths[h+k,rr,fork+1,0] for k in (0,4,8))
                middle |= (low<mid)&(mid<high)
                distinct45 |= low<high
                for k in (0,4,8):
                    distinct60 |= paths[h+k,rr,fork+2,0]!=paths[h+k+2,rr,fork+2,0]
            distinct75 = (paths[::2]!=paths[1::2]).any(axis=(0,2,3))
            unique = np.array([len(np.unique(paths[:,j].reshape(24,-1),axis=0)) for j in rr])
            assert ((unique>1)==(first|distinct45|distinct60|distinct75)).all()
            # With a fixed continuation, a 30 minute pair must coincide if its first delivery is identical.
            np.testing.assert_array_equal(paths[:12,~first],paths[12:,~first])
            comparisons = {end:totals(paths[12:],end)-totals(paths[:12],end) for end in (95,120)}
            for day in np.unique(ds):
                assert day not in seen
                seen.add(day)
                take = ds==day
                np.testing.assert_array_equal(member[take],np.arange(5))
                authority.append(dict(seed=seed,world=world,day=day,members=take.sum(),two30=first[take].sum(),
                                      two45=distinct45[take].sum(),third45=middle[take].sum(),
                                      two60=distinct60[take].sum(),two75=distinct75[take].sum(),
                                      unique_total=unique[take].sum(),maximum=unique[take].max(),batch_runs=sim))
                values = {end:v[:,take].mean(axis=1) for end,v in comparisons.items()}
                for arm in range(12):
                    row = dict(seed=seed,world=world,day=day,continuation=arm,changed30=first[take].sum())
                    for end,v in values.items():
                        for label,n in zip(("air","nh","do","mean_nh"),v[arm]):
                            row[f"{label}_{end}"] = n
                    a,b = row["air_95"],row["air_120"]
                    row["reversed"] = abs(a)>1e-7 and abs(b)>1e-7 and np.sign(a)!=np.sign(b)
                    paired.append(row)
        assert seen==set(calendar.loc[calendar.code>0,"day"])
    a,p = pd.DataFrame(authority),pd.DataFrame(paired)
    assert len(hashes)==60
    assert (p.groupby(["seed","world","day"]).size()==12).all()
    a.to_csv(HERE/"authority.csv",index=False)
    p.to_csv(HERE/"paired_effects.csv",index=False)
    audit_pairs(root,partial=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")
    print(a.groupby(["seed","world"])[["two30","two45","third45","two60","two75"]].sum().to_string())
    print(len(p),int(p.reversed.sum()),"date comparisons, sign reversals",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
