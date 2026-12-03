"""Attribute period-transfer gaps to within-day targeting and plan frequencies."""
import argparse
import hashlib
import importlib.util
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("raw_physics",HERE.parent/"e462"/"verify.py")
raw=importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw)
STAGES=("fit","check")
WORLDS=("raw","refit")
MODES=("observed","within_day","within_code")
VALUES=("saving_pct","air","nh","do","mean_nh4")
PROJECT="e464_locked_period_policy"


def partition(day,code,mode):
    group=np.rec.fromarrays([day,code]) if mode=="within_day" else code
    _,block=np.unique(group,return_inverse=True)
    return [np.flatnonzero(block==g) for g in np.unique(block)]


def expectation(phys,chosen,blocks,enumerate_dates):
    # Unit-level plan frequencies also give the marginals of one common across-model permutation.
    expected=np.empty_like(phys[:,0])
    for rows in blocks:
        ids=chosen[rows]
        freq=np.bincount(ids,minlength=phys.shape[1])/len(ids)
        expected[rows]=np.einsum("k,nkv->nv",freq,phys[rows])
        pairwise=phys[rows[:,None],ids[None,:]].mean(axis=1)
        np.testing.assert_allclose(pairwise,expected[rows],rtol=0,atol=1e-8)
        if enumerate_dates:
            assert len(rows)<=5
            perms=np.array(list(permutations(range(len(rows)))))
            values=phys[rows[None,:],ids[perms]].mean(axis=(0,1))
            np.testing.assert_allclose(values,expected[rows].mean(axis=0),rtol=0,atol=1e-8)
    return expected.mean(axis=0)


def audit(root,seed,stage,smoke):
    folder=f"s{seed}"
    records,details,hashes=[],[],[]
    pair_keys=None
    for world in WORLDS:
        name=f"{stage}_{world}.npz"
        with np.load(root/"e416_four_flow_choices"/folder/name) as br,np.load(
                root/"e325_overnight"/folder/stage/world/"neutral.npz") as off,np.load(
                root/"e438_robust_flow_allocation"/folder/name) as tails:
            day,member,code=br["day"],br["member"],br["code"]
            if pair_keys is None:
                pair_keys=day,member,code
            for key,original in zip(("day","member","code"),pair_keys):
                np.testing.assert_array_equal(br[key],original)
            for key in ("day","member"):
                np.testing.assert_array_equal(off[key],br[key])
                np.testing.assert_array_equal(tails[key],br[key])
            paths=br["paths"][tails["masks"]]
            neutral=np.stack([off[k] for k in ("air","nh4","max_do")],axis=-1)
            blocks={m:partition(day,code,m) for m in MODES[1:]}
            for source in STAGES:
                src=root/PROJECT/folder/f"{source}_period_{name}"
                with np.load(src) as select:
                    ids=np.searchsorted(tails["masks"],select["mask"])
                    np.testing.assert_array_equal(tails["masks"][ids],select["mask"])
                    for key in ("day","member"):
                        np.testing.assert_array_equal(select[key],br[key])
                    assert np.all(ids[code==0]==0)
                hashes.append(f"{hashlib.sha256(src.read_bytes()).hexdigest()}  {folder}/{src.name}")
                for m,b in blocks.items():
                    details.append(dict(seed=seed,source=source,stage=stage,world=world,mode=m,
                                        active_blocks=sum(code[g[0]]!=0 for g in b),
                                        varying_blocks=sum(np.unique(ids[g]).size>1 for g in b),
                                        varying_rows=sum(len(g) for g in b if np.unique(ids[g]).size>1)))
                for end in ("day","carry","nh4","water"):
                    if end in ("day","carry"):
                        n=95 if end=="day" else 120
                        a,b=paths[:,:,:n],neutral[:,:n]
                    else:
                        a=np.concatenate((paths[:,:,:96],tails[end]),axis=2)
                        b=np.concatenate((neutral[:,:96],tails["neutral_"+end]),axis=1)
                    base=raw.measures(b).mean(axis=0)
                    phys=raw.measures(a).swapaxes(0,1)
                    observed=phys[np.arange(len(ids)),ids].mean(axis=0)
                    for mode in MODES:
                        value=observed if mode=="observed" else expectation(phys,ids,blocks[mode],mode=="within_day")
                        diff=value-base
                        pct=-100*diff[0]/base[0]
                        safe=(diff[1:]<=np.array([0.,0.,.05])+1e-9).all()
                        records.append(dict(seed=seed,source=source,stage=stage,world=world,endpoint=end,mode=mode,
                                            safe=safe,half=safe and pct>=.5-1e-9,**dict(zip(VALUES,[pct,*diff]))))
    return records,details,hashes


def report(root,smoke):
    records,details,hashes=[],[],[]
    for seed in ([10] if smoke else range(10,15)):
        for stage in STAGES:
            r,d,h=audit(root,seed,stage,smoke)
            records.extend(r)
            details.extend(d)
            hashes.extend(h)
    result=pd.DataFrame(records)
    key=["seed","source","stage","world","endpoint"]
    orig=pd.read_csv(HERE.parent/"e464"/"metrics.csv").query("method=='period' and execution=='hard'").set_index(key)
    current=result.query("mode=='observed'").set_index(key)
    np.testing.assert_allclose(current[list(VALUES)],orig.loc[current.index,list(VALUES)],atol=1e-8,rtol=0)
    np.testing.assert_array_equal(current.half.to_numpy(),orig.loc[current.index,"half"].to_numpy())
    attribution=[]
    for labels,d in result.groupby(["seed","stage","world","endpoint"]):
        seed,stage,world,end=labels
        other="fit" if stage=="check" else "check"
        frame=d.set_index(["source","mode"])
        gap=np.stack([frame.loc[(stage,m),list(VALUES)].to_numpy(float)-frame.loc[(other,m),list(VALUES)].to_numpy(float)
                      for m in MODES])
        parts=[gap[0]-gap[1],gap[1]-gap[2],gap[2]]
        np.testing.assert_allclose(np.sum(parts,axis=0),gap[0],rtol=0,atol=1e-9)
        for part,row in zip(("within_day_targeting","between_day_targeting","within_code_mix","total"),[*parts,gap[0]]):
            attribution.append(dict(seed=seed,stage=stage,world=world,endpoint=end,part=part,**dict(zip(VALUES,row))))
    if smoke:
        print("verified both periods, raw physical anchors, permutations and additive identity",flush=True)
        return
    result.to_csv(HERE/"metrics.csv",index=False)
    result.query("endpoint in ['day','carry']").groupby(["seed","source","mode","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    pd.DataFrame(attribution).to_csv(HERE/"attribution.csv",index=False)
    pd.DataFrame(details).to_csv(HERE/"variation.csv",index=False)
    (HERE/"choices.sha256").write_text("\n".join(sorted(hashes))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    report(args.root,args.smoke)
