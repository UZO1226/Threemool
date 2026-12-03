"""Rebuild all branch integrals, support masks, lower bounds and witnesses."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590.verify import scalar_case
from e581.verify import integrate
from e438.certificate import physical
from e599.support import part


def verify(root):
    choices,metrics,bounds,floors = [part.read(HERE/(k+".csv")) for k in ("choices","metrics","bounds","floors")]
    logs = part.read(HERE.parent/"e598"/"decisions.csv").query("method=='keep'")
    donors = logs.query("stage=='fit'")
    ref = part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    checked = floor_count = 0
    for seed in range(10,15):
        for stage in ("fit","check"):
            fix_counts = {}
            for world in ("raw","refit"):
                key = (seed,stage,world)
                (day,member,routes,paths,off),_,_ = scalar_case(root,*key)
                index = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
                rr = np.arange(len(day))
                saved = ref.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(index)
                p = saved.program.fillna(0).to_numpy(int)
                masks = routes[27+part.late.options(p),rr[:,None]]
                base = paths[masks[:,0],rr]
                current = logs.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(index)
                for source in ("own","pooled"):
                    dates = donors if source=="pooled" else donors[donors.seed==seed]
                    eligible = np.zeros(len(rr),bool)
                    for r,row in enumerate(current.itertuples()):
                        if pd.notna(row.parent):
                            ds = dates[(dates.parent==row.parent)&(pd.to_datetime(dates.day)+pd.Timedelta(days=1)<pd.Timestamp(row.cutoff))]
                            eligible[r]=all(ds[ds.world==w].day.nunique()>=2 for w in ("raw","refit"))
                    for horizon in ("original","long"):
                        idx = dict(seed=seed,stage=stage,world=world,source=source,horizon=horizon)
                        def select(d,**more):
                            mask = np.ones(len(d),bool)
                            for k,v in (idx|more).items():
                                if k in d:
                                    mask &= (d[k]==v)
                            return d[mask]
                        for row in select(floors).itertuples():
                            delta = physical(paths[:,:,:row.end])[masks,rr[:,None]] - physical(off[:,:row.end])[:,None]
                            best = np.where(eligible[:,None],delta.min(1),delta[:,0]).mean(0)
                            best[0] *= -100/integrate(off,row.end)[0]
                            np.testing.assert_allclose(best,[row.max_saving,row.min_nh,row.min_do,row.min_mean_nh],rtol=0,atol=1e-8)
                            floor_count+=1
                        for scope,g in select(choices).groupby("scope"):
                            assigned = g.set_index(["day","member"]).loc[index]
                            ids = assigned["tail"].to_numpy()
                            np.testing.assert_array_equal(eligible,assigned.supported)
                            trace = paths[masks[rr,ids],rr]
                            changed = (trace[:,:,0]!=base[:,:,0]).any(1)
                            np.testing.assert_array_equal(changed,assigned.changed)
                            if scope=="path":
                                total_key=(source,horizon)
                                fix_counts[total_key]=fix_counts.get(total_key,0)+np.count_nonzero(~eligible&changed)
                            else:
                                assert (ids[~eligible]==0).all()
                            for row in select(metrics,scope=scope).itertuples():
                                baseline = integrate(off,row.end)
                                delta = integrate(trace,row.end)-baseline
                                np.testing.assert_allclose(np.r_[delta,-100*delta[0]/baseline[0]],
                                    [row.air,row.nh,row.do,row.mean_nh,row.saving],rtol=0,atol=1e-8)
                                checked+=1
            for (source,horizon),count in fix_counts.items():
                b=bounds.query("seed==@seed and stage==@stage and horizon==@horizon and source==@source and scope=='path'").iloc[0]
                assert count==b.required and (count==0)==b.supported_only
    assert checked==len(metrics) and floor_count==len(floors)
    print(f"Verified {checked} physical endpoints and {floor_count} single-metric bounds")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
