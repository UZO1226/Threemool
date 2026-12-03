"""Validate saved mixture weights and separating prices against independent physical totals."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from mixture_capacity import HERE,FIELDS,KEY,LIMIT,SCALE,SIZE,prior
from sensor_tables import replay
from contexts import PROJECT,sources,reached
from check_history import sensor,physical


def verify(root):
    index = ["seed","stage","world","end","field"]
    key = ["size","seeds","scope"]
    bounds = pd.read_csv(HERE/"bounds.csv",dtype={"seeds":str}).set_index(key)
    weight = pd.read_csv(HERE/"weights.csv",dtype={"seeds":str}).groupby(key)
    certificates = pd.read_csv(HERE/"certificates.csv",dtype={"seeds":str}).groupby(key)
    assert set(weight.groups)==set(certificates.groups)==set(bounds.index)
    old = pd.read_csv(HERE.parent/"e683/decisions.csv").query("mode=='requested'").set_index(KEY).sort_index()
    raw,inputs = {},reached.logs()
    for cell in old.groupby(level=KEY[:3]).groups:
        seed,stage,world = cell
        day,member,code,_,off,release,_ = sources(root,cell,inputs)
        with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as archive:
            paths = np.stack((release,archive["traces"]),axis=1).reshape(12,*off.shape)
        rr = np.arange(len(day))
        idx = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        cold = old.loc[cell].loc[idx].step.to_numpy()<0
        arms = np.zeros((len(day),len(SIZE)),int)
        for i in np.flatnonzero(~cold):
            t = 15+6*((code[i]-1)//3) if code[i] else 2
            x = np.stack([np.concatenate([sensor(path[i],t+j) for j in range(3)]) for path in paths[::2]])
            arms[i] = [replay(k,x) for k in range(len(SIZE))]
        for end in prior.nearby.ENDS:
            neutral = physical(off,end).mean(axis=0)
            delta = physical(paths,end)[arms,rr[:,None]].mean(axis=0)-neutral
            delta[:,0] *= 100/neutral[0]
            raw.update({(*cell,end,f):delta[:,j] for j,f in enumerate(FIELDS)})
    for group,result in bounds.iterrows():
        w = weight.get_group(group)
        g = certificates.get_group(group)
        rows = list(g[index].itertuples(index=False,name=None))
        expect = [k for k in raw if str(k[0]) in group[1].split("|") and group[2] in (k[1],"both")]
        assert set(rows)==set(expect) and len(rows)==len(expect)
        v = np.stack([raw[k] for k in rows])
        mixture = v[:,w.rule]@w.weight.to_numpy()
        np.testing.assert_allclose(mixture,g.expected,atol=1e-8,rtol=0)
        ix = [FIELDS.index(f) for f in g.field]
        assert w.weight.min()>=0 and g.dual.min()>=-1e-10
        np.testing.assert_allclose([w.weight.sum(),g.dual.sum()],[1,1],atol=1e-9,rtol=0)
        upper = ((mixture-LIMIT[ix])/SCALE[ix]).max()
        lower = (g.dual.to_numpy()@((v-LIMIT[ix,None])/SCALE[ix,None])).min()
        np.testing.assert_allclose([upper,lower],[result.upper,result.lower],rtol=0,atol=1e-8)
        assert result.mixture==("yes" if upper<=1e-8 else "no" if lower>1e-8 else "uncertain")
    print(f"{len(bounds)} sets of primal and dual certificates verified from physical outcomes")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
