"""Post-hoc decomposition of the two fitted stages with the middle controller held fixed."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from observed_response_policy import HERE,ResponseController,KEY,prior,native,score,verify_endpoints
from e682.first_change import first_change
from contexts import PROJECT,reached,sources


def run(root):
    bank,_,_ = prior.nearby.load(root)
    x,contexts = native(root,bank)
    result = pd.read_csv(HERE/"decisions.csv")
    regular = pd.read_csv(HERE/"metrics.csv")
    frame = bank.frame
    ix = pd.MultiIndex.from_frame(frame[KEY])
    controls = {m:g.set_index(KEY).loc[ix] for m,g in result.groupby("mode")}
    methods = ("early","response")
    folder = root/"e685_observed_supply_response"
    allmodels = {}
    for m in methods:
        with np.load(folder/f"{m}.npz") as f:
            allmodels[m] = {k[:-7]:ResponseController.restore(f,k[:-7]) for k in f if k.endswith("_center")}
    arms = {}
    for first in methods:
        for last in methods:
            selected = np.empty(len(frame),int)
            for (c,cut),r in controls[first].groupby(["training_context","cutoff"]).indices.items():
                label = f"{c}_{cut}"
                f,l = (allmodels[m][label] for m in (first,last))
                for k in vars(f):
                    np.testing.assert_array_equal(getattr(f,k)[1:4],getattr(l,k)[1:4])
                rank = f.choose(0,x[r,0,:5])
                for p in np.unique(rank):
                    ids = r[rank==p]
                    branch = 2*p+f.choose(1+p,x[ids,2*p,:10])
                    for b in np.unique(branch):
                        rows = ids[branch==b]
                        selected[rows] = 2*b+l.choose(4+b,x[rows,b,:15])
            if first==last:
                np.testing.assert_array_equal(selected,controls[first].arm)
            arms[first+"_"+last] = selected
    log = pd.concat([frame[KEY].assign(row=np.arange(len(frame)),mode=k,arm=a) for k,a in arms.items()])
    metrics,seeds = score(bank,log)
    verify_endpoints(root,log,metrics)
    for m in methods:
        key = prior.nearby.policy.KEY+["end","control"]
        a = metrics.loc[metrics["mode"].eq(m+"_"+m)].set_index(key)
        b = regular.loc[regular["mode"].eq(m)].set_index(key).loc[a.index]
        np.testing.assert_allclose(a.saving,b.saving,atol=1e-9,rtol=0)
    counts = []
    logs = reached.logs()
    for key,r in frame.groupby(prior.nearby.policy.KEY).indices.items():
        seed,stage,world = key
        _,_,code,_,off,release,_ = sources(root,key,logs)
        with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as file:
            paths = np.stack((release,file["traces"]),axis=1).reshape(12,*off.shape)
        for first in methods:
            old,new = (arms[first+"_"+m][r] for m in methods)
            np.testing.assert_array_equal(old//2,new//2)
            rows = np.arange(len(r))
            change = first_change(paths[old,rows],paths[new,rows],code)
            assert np.isin(change,[0,75]).all()
            counts.append(dict(zip(prior.nearby.policy.KEY,key))|dict(first=first,active=int((code>0).sum()),
                new_corrections=int(((old%2==0)&(new%2==1)&(code>0)).sum()),
                cancelled=int(((old%2==1)&(new%2==0)&(code>0)).sum()),physical=int((change==75).sum())))
    pd.DataFrame(counts).to_csv(HERE/"terminal_changes.csv",index=False)
    metrics.to_csv(HERE/"stage_metrics.csv",index=False)
    seeds.to_csv(HERE/"stage_seeds.csv",index=False)
    print(metrics.query("control=='policy' and end==120").groupby(["mode","stage"]).saving.mean().unstack().round(3))


if __name__=="__main__":
    run(Path(sys.argv[1]))
