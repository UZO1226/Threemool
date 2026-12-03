"""Rebuild both guarded deliveries and solve feasibility directly on four offered arms."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e616 import verify as prior
from e623.verify import costs
from e624.verify import replacements


def run(root):
    keys, ids = prior.KEY, prior.ID
    offers = pd.read_csv(HERE/"offers.csv").groupby(keys)
    bounds = pd.read_csv(HERE/"bounds.csv").set_index(keys)
    choices = pd.read_csv(HERE.parent/"e626/decisions.csv").groupby(keys)
    sources = pd.read_csv(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(keys)
    menus = pd.read_csv(HERE.parent/"e616/decisions.csv").query("method=='table'").groupby(keys)
    seen = 0
    for key, g in offers:
        (day, member, routes, paths, off), code, _ = prior.scalar_case(root, *key)
        index = pd.MultiIndex.from_arrays([day, member], names=ids)
        src = sources.get_group(key).set_index(ids).reindex(index)
        ranks = menus.get_group(key).set_index(ids).reindex(index)[prior.AC].fillna(0).to_numpy(int)
        saved = g.set_index(ids).loc[index]
        early = choices.get_group(key).set_index(ids).loc[index]
        rr = np.arange(len(day))
        options = prior.part.late.options(src.program.fillna(0).to_numpy(int))
        route = routes[27+options, rr[:, None]]
        traces = paths[route[rr[:, None], ranks], rr[:, None]]
        arms = saved[["low_keep","low_change","high_keep","high_change"]].to_numpy()
        np.testing.assert_array_equal(saved.active, code>0)
        for r in rr:
            step = int(15+6*((code[r]-1)//3)) if code[r] else 0
            assert step == saved.start.iloc[r]
            for j, field in ((0,"low_id"),(2,"high_id")):
                anchor = list(ranks[r]).index(early[field].iloc[r])
                assert anchor == arms[r,j]
                alternatives = [a for a, candidate in enumerate(traces[r]) if
                                np.array_equal(candidate[:step+1], traces[r,anchor,:step+1])
                                and candidate[step+1,0] != traces[r,anchor,step+1,0]]
                assert arms[r,j+1] == (alternatives[0] if alternatives else anchor)
            seen += 1
        allowed = traces[rr[:,None], arms]
        for candidates, field in ((allowed,"possible"),(traces,"full")):
            norm = []
            for end in (95,120):
                neutral = costs(off, end)
                values = np.stack([costs(t,end)-neutral for t in candidates.swapaxes(0,1)], axis=1)/len(rr)
                values[...,0] *= 100/neutral[:,0].mean()
                norm.append(values)
            shape = candidates.shape[:2]
            minimum = replacements(np.concatenate(norm,axis=-1), np.ones(shape,bool), np.zeros(shape,bool))
            assert (minimum == 0) == bounds.loc[key,field]
    assert seen == 1200
    print(f"Verified {seen} two-stage menus and 40 four-arm or unrestricted feasibility results")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
