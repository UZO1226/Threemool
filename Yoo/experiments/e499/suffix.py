"""Check reachable continuations when the first commands of the donor plan are committed."""
import argparse
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e498"))
import revision

info=revision.info
WORLDS=revision.WORLDS


def options(base,locked,preserve):
    kept=base&((1<<locked)-1)
    slots=range(locked,4)
    results=[base]
    if preserve:
        count=(base-kept).bit_count()
        for order in permutations(slots):
            results.append(kept+sum(1<<t for t in order[:count]))
    else:
        for bits in range(1<<len(slots)):
            plan=kept
            for t in slots:
                if (bits<<(locked)) & (1<<t) and plan.bit_count()<2:
                    plan|=1<<t
            results.append(plan)
    expected={int(m) for m in info.MASKS if m&((1<<locked)-1)==kept and
              (not preserve or int(m).bit_count()==base.bit_count())}
    assert set(results)==expected
    return results


def run(root,pilot):
    bounds,witness,metrics=[],[],[]
    for seed in ([10] if pilot else range(10,15)):
        for stage in (("fit",) if pilot else ("fit","check")):
            cases={w:revision.read(root,seed,stage,w) for w in WORLDS}
            flags={}
            for locked in range(4):
                for preserve in (True,False):
                    per={}
                    for w,(c,menus) in cases.items():
                        base=menus["sources"][:,0]
                        idx=np.searchsorted(info.MASKS,[options(int(m),locked,preserve) for m in base])
                        row=np.arange(len(base))
                        np.testing.assert_array_equal(info.MASKS[idx[:,0]],base)
                        start=np.where(c[2]>0,14+6*((c[2]-1)//3),120)
                        fixed=np.arange(120)<(start+locked)[:,None]
                        parent=c[5][idx[:,0],row]
                        for ids in np.unique(idx.T,axis=0):
                            np.testing.assert_array_equal(c[5][ids,row][fixed],parent[fixed])
                        per[w]=(idx,c[4][row[:,None],idx])
                    for mode,worlds in (("paired",WORLDS),("free",("raw",)),("free",("refit",))):
                        total=np.concatenate([per[w][1] for w in worlds],axis=2)
                        # Identical action maps can be dropped even when both plants are constrained.
                        joined=np.concatenate([per[w][0] for w in worlds],axis=0)
                        _,representatives=np.unique(joined.T,axis=0,return_index=True)
                        entries=np.sort(representatives)
                        choice=info.feasible(total[:,entries],False)
                        ok=choice is not None
                        tag=dict(seed=seed,stage=stage,locked=locked,preserve=preserve,mode=mode,worlds="+".join(worlds))
                        bounds.append(dict(**tag,passed=ok))
                        flags[locked,preserve,mode,worlds]=ok
                        if not ok:
                            continue
                        pick=entries[choice]
                        for w in worlds:
                            c=cases[w][0]
                            ri=np.arange(len(c[0]))
                            idx=per[w][0][ri,pick]
                            trace=c[5][idx,ri]
                            for r in ri:
                                witness.append(dict(**tag,world=w,day=c[0][r],member=c[1][r],choice=pick[r],mask=info.MASKS[idx[r]]))
                            for j,end in enumerate((95,120)):
                                val,base=[info.assign.raw.measures(x[:,:end]).mean(0) for x in (trace,c[6])]
                                diff=val-base
                                score=np.r_[100*diff[0]/base[0],diff[1:]]
                                np.testing.assert_allclose(score,per[w][1][ri,pick,j].sum(0),rtol=0,atol=1e-8)
                                assert (score<=info.LIMIT+1e-8).all()
                                metrics.append(dict(**tag,world=w,end=end,saving_pct=-score[0],air_m3=diff[0],
                                                    nh_min=diff[1],do_min=diff[2],mean_nh=diff[3]))
                    assert flags[locked,preserve,"paired",WORLDS]<=all(flags[locked,preserve,"free",(w,)] for w in WORLDS)
                for w in WORLDS:
                    assert flags[locked,True,"free",(w,)]<=flags[locked,False,"free",(w,)]
            assert flags[0,False,"paired",WORLDS]
            for w in WORLDS:
                for keep in (True,False):
                    f=[flags[l,keep,"free",(w,)] for l in range(4)]
                    assert f==sorted(f,reverse=True)
            print(seed,stage,"verified remaining schedule sets",flush=True)
    if not pilot:
        for name,rows in (("bounds",bounds),("witness",witness),("metrics",metrics)):
            d=pd.DataFrame(rows)
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.groupby(["seed","locked","preserve","mode","stage"]).passed.all().unstack().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,a.pilot)
