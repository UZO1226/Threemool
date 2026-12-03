"""Learn a selector from earlier, fully observed proposals and physical outcomes."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e608 import routing
from e598 import table
from e438.certificate import physical

part=routing.part
REF=routing.portfolio.NAMES.index("natural")
ORDER=[REF,*[k for k in range(10) if k!=REF]]
METHODS=("natural","own","pooled","constant","nine")


def recorded(f,cases,offers):
    bank=[]
    for world,(day,member,routes,paths,off) in zip(("raw","refit"),cases):
        g=f[f.world==world].copy().reset_index(drop=True)
        np.testing.assert_array_equal(day,g.day)
        np.testing.assert_array_equal(member,g.member)
        rr=np.arange(len(day))
        tails=offers[f.world==world][:,ORDER]
        mask=routes[tails,rr[:,None]]
        deltas,bases=[],[]
        for end in (95,120):
            base=physical(off[:,:end])
            deltas.append(physical(paths[:,:,:end])[mask,rr[:,None]]-base[:,None])
            bases.append(base[:,0])
        bank.append((g,np.stack(deltas,axis=2),np.stack(bases,axis=1)))
    return bank


def run(root,pilot):
    past={}
    for seed in range(10,15):
        f,cases,offers=routing.bank(root,seed,"fit")
        past[seed]=recorded(f,cases,offers)
    ref=part.read(HERE.parent/"e601"/"metrics.csv").query("method=='natural'").set_index(["seed","stage","world","end"])
    @lru_cache(None)
    def learn(source,cutoff,method):
        banks=list(past.values()) if source==0 else [past[source]]
        if method=="nine":
            banks=[[(f,c[:,:9],b) for f,c,b in blocks] for blocks in banks]
        return table.learn(banks,cutoff,"constant" if method=="constant" else "split")
    scores,logs=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,offers=routing.bank(root,seed,stage)
            for world,(day,member,routes,paths,off) in zip(("raw","refit"),cases):
                g=frame[frame.world==world].reset_index(drop=True)
                panel=offers[frame.world==world]
                rr=np.arange(len(day))
                active=rr[g.program.notna().to_numpy()]
                key=dict(seed=seed,stage=stage,world=world)
                for method in METHODS:
                    names=np.full(len(rr),REF,int)
                    for r in active:
                        date=min(day) if stage=="check" else day[r]
                        cutoff=part.late.gate.monday(np.datetime64(date,"D"))
                        if method=="natural":
                            policy,dates={},[]
                        else:
                            policy,dates,_=learn(seed if method=="own" else 0,cutoff,method)
                        assert not dates or np.datetime64(dates[-1])+1<cutoff
                        parent=int(g.parent[r])
                        field,threshold,left,right=policy.get(parent,(-1,0.,0,0))
                        branch=left if field<0 or g.loc[r,part.FIELDS[field]]<=threshold else right
                        names[r]=ORDER[branch]
                        tail=panel[r,names[r]]
                        logs.append(dict(**key,day=day[r],member=member[r],parent=parent,method=method,
                                         cutoff=str(cutoff),latest=dates[-1] if dates else "",days=len(dates),
                                         field=field,threshold=threshold,left=ORDER[left],right=ORDER[right],
                                         route=names[r],tail=tail))
                    masks=routes[panel.T,rr]
                    trace=paths[masks[names,rr],rr]
                    rows=list(part.late.stump.score(trace,off,method,key))
                    if method=="natural":
                        for row in rows:
                            cols=["air","nh","do","mean_nh","saving"]
                            original=ref.loc[seed,stage,world,row["end"]]
                            np.testing.assert_allclose([row[c] for c in cols],original[cols].to_numpy(float),atol=1e-8,rtol=0)
                    scores.extend(rows)
                    if method=="pooled":
                        scores.extend(part.late.stump.shuffle(masks,paths,off,names,day,active,key))
                if pilot:
                    return
    pd.DataFrame(scores).to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(logs).to_csv(HERE/"decisions.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
