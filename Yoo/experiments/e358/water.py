"""Compare water excursions against both the original pulse and no intervention."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def analyze(root):
    rows=[]
    for path in sorted((root/"e358_bounded_ammonia_pi").glob("s*/*/*/both.npz")):
        seed,stage,world=path.parent.relative_to(root/"e358_bounded_ammonia_pi").parts
        cell=Path(seed)/stage/world
        with np.load(path) as new, np.load(root/"e325_overnight"/cell/"interleaved.npz") as old, \
                np.load(root/"e325_overnight"/cell/"neutral.npz") as base:
            for k in ("day","member"):
                np.testing.assert_array_equal(new[k],old[k])
                np.testing.assert_array_equal(new[k],base[k])
            for index,(name,key,threshold) in enumerate((("nh","nh4",4.),("do","max_do",2.)),1):
                n,p,f=base[key]>threshold,old[key]>threshold,new["trace"][:,:,index]>threshold
                for h,end in (("day",95),("total",120)):
                    # Frequencies in minutes per episode, not independent observations.
                    lengths=np.bincount((4*n[:,:end]+2*p[:,:end]+f[:,:end]).ravel(),minlength=8)*15/len(n)
                    verify=np.asarray([(f[:,:end].sum()-n[:,:end].sum()),(p[:,:end].sum()-n[:,:end].sum()),
                                       (f[:,:end].sum()-p[:,:end].sum())])*15/len(n)
                    extra_f=lengths[1]+lengths[3]-lengths[4]-lengths[6]
                    extra_p=lengths[2]+lengths[3]-lengths[4]-lengths[5]
                    new_vs_p=lengths[1]+lengths[5]
                    removed_vs_p=lengths[2]+lengths[6]
                    np.testing.assert_allclose([extra_f,extra_p,new_vs_p-removed_vs_p],verify,rtol=0,atol=1e-9)
                    rows.append(dict(seed=int(seed[1:]),stage=stage,world=world,horizon=h,measure=name,
                                 original_vs_neutral=extra_p,pi_vs_neutral=extra_f,added_vs_original=new_vs_p,
                                 removed_vs_original=removed_vs_p,pi_vs_original=verify[-1]))
    table=pd.DataFrame(rows)
    assert len(table)==80
    m=pd.read_csv(HERE/"metrics.csv")
    for arm,col in (("both","pi_vs_neutral"),("original","original_vs_neutral")):
        melted=m[m.arm==arm].melt(id_vars=["seed","stage","world","horizon"],value_vars=["nh","do"],var_name="measure")
        paired=table.merge(melted,validate="one_to_one",on=["seed","stage","world","horizon","measure"])
        assert len(paired)==80
        np.testing.assert_allclose(paired[col],paired.value,atol=1e-8,rtol=0)
    table.to_csv(HERE/"water_changes.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    analyze(p.parse_args().root)
