"""Compare paired policies at the first divergence in their delivered air."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from contexts import HERE, PROJECT, sources, reached, prior
from e682.route import MODES, nearby


def first_change(original, selected, code):
    different = selected[..., 0] != original[..., 0]
    any_change = different.any(axis=1)
    step = different.argmax(axis=1)
    before = (np.arange(selected.shape[1]) < step[:, None]) | ~any_change[:, None]
    np.testing.assert_array_equal(original[before], selected[before])
    start = 12 + 6 * ((code - 1) // 3)
    relative = step - start
    assert ((code[any_change] > 0) & (relative[any_change] >= 3) & (relative[any_change] < 11)).all()
    return np.select([~any_change, relative == 3, relative == 4], [0, 45, 60], default=75)


def compare(root, reference):
    basefile = HERE.parent/"e674/decisions.csv"
    original = pd.read_csv(basefile).query("mode=='sensor'").set_index(prior.KEY)
    before = pd.read_csv(HERE.parent/"e674/metrics.csv").query("mode=='sensor' and control=='policy'")
    path = HERE.parent/"e679" if reference else HERE
    modes = ("expanded", "fixed_scale") if reference else MODES
    decisions = pd.read_csv(path/"decisions.csv").set_index(prior.KEY)
    metric = pd.read_csv(path/"metrics.csv").query("control=='policy'")
    endpoint = nearby.policy.KEY + ["end"]
    before = before.set_index(endpoint)
    groups = [(m, "sensor") for m in modes]
    if not reference:
        groups.append(("requested", "first_full"))
    log = reached.logs()
    records = []
    for key, subset in original.groupby(nearby.policy.KEY):
        seed, stage, world = key
        day, member, code, _, off, release, _ = sources(root,key,log)
        ids = pd.MultiIndex.from_arrays([[v]*len(day) for v in key]+[day,member],names=prior.KEY)
        with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as archive:
            paths = np.stack((release,archive["traces"]), axis=1).reshape(12,*off.shape)
        rr = np.arange(len(day))
        arms = {"sensor": subset.loc[ids,"arm"].to_numpy()}
        for mode in modes:
            arms[mode] = decisions.loc[decisions["mode"].eq(mode)].loc[ids,"arm"].to_numpy()
        for mode, ref in groups:
            selected, old = (paths[arms[k],rr] for k in (mode,ref))
            minute = first_change(old,selected,code)
            for end in nearby.ENDS:
                base_air = prior.physical(off,end)[:,0].mean()
                difference = prior.physical(selected,end)-prior.physical(old,end)
                table = metric.loc[metric["mode"].eq(mode)].set_index(endpoint)
                baseline = before if ref=="sensor" else metric.loc[metric["mode"].eq(ref)].set_index(endpoint)
                fields = list(nearby.FIELDS) + ["saving"]
                delta = (table.loc[(*key,end),fields]-baseline.loc[(*key,end),fields]).to_numpy(float)
                parts = []
                for t in (0,45,60,75):
                    group = minute==t
                    effect = difference[group].sum(axis=0)/len(rr)
                    values = np.r_[effect,-100*effect[0]/base_air]
                    parts.append(values)
                    records.append(dict(zip(nearby.policy.KEY,key)) | dict(mode=mode,reference=ref,
                        first_minute=t,end=end,active_rows=int((group & (code>0)).sum())) | dict(zip(fields,values)))
                np.testing.assert_allclose(np.sum(parts,axis=0),delta,atol=1e-7,rtol=0)
    output = "reference_first_changes.csv" if reference else "first_changes.csv"
    data = pd.DataFrame(records)
    if reference:
        counts = data.query("end==95 and first_minute>0").groupby(["mode","stage"]).active_rows.sum()
        archived = pd.read_csv(path/"support.csv").groupby(["mode","stage"]).path_changed.sum()
        np.testing.assert_array_equal(counts,archived.loc[counts.index])
    data.to_csv(HERE/output,index=False)
    print(data.loc[data.end==95].groupby(["mode","reference","stage","first_minute"]).active_rows.sum().unstack().to_string())


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--reference",action="store_true")
    args = parser.parse_args()
    compare(args.root,args.reference)
