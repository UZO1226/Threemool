"""Replay sampled calibration flows online and check every support-restricted witness."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e600 import calibration as cal
from e600.opportunity import donors
from e581.verify import integrate
from e590.verify import scalar_case

part = cal.part


def verify(root,seed_only=None):
    log = part.read(HERE/"choices.csv")
    shared = log[log.supported].groupby(["seed","mode","source","horizon","parent"])
    assert shared[["col","threshold","left","right"]].nunique().le(1).all().all()
    metrics = part.read(HERE/"metrics.csv")
    cutoff = part.read(HERE.parent/"e598"/"decisions.csv").query("method=='keep'")
    after = part.read(part.late.HERE/"decisions.csv").query("method=='after'")
    archive = {mode:donors(root,mode) for mode in ("natural","balanced")}
    check_count = simulations = 0
    diversity = []
    seeds = range(10,15) if seed_only is None else [seed_only]
    for seed in seeds:
        study = part.late.tree.dose.pi.HistoricalStudy(seed,root/cal.PROJECT)
        for world in ("raw","refit"):
            frame,cost,vol = cal.blocks(study.out/f"{world}.npz")
            for (day,member),batch in frame.groupby(["day","member"]):
                actual_flows = batch.volume.nunique()
                physical_menus = len(np.unique(cost[batch.index].reshape(len(batch),-1),axis=0))
                assert 1<=actual_flows<=2 and 1<=physical_menus<=11
                diversity.append(dict(seed=seed,world=world,day=day,member=member,flows=actual_flows,menus=physical_menus))
            assert frame.groupby(["day","member"]).natural.sum().eq(1).all()
            assert frame.groupby(["day","member"]).parent.nunique().eq(len(cal.transfer.direct.IDS)).all()
            parent = int(cal.transfer.direct.IDS[(seed+(world=="refit"))%len(cal.transfer.direct.IDS)])
            take = (frame.parent==parent).to_numpy()
            sub = frame[take]
            dates = list(sub.day.unique())
            assert len(dates)==24 and set(pd.DatetimeIndex(dates).weekday)=={4,5}
            study.dates["calibration"] = dates
            n = len(sub)
            code = np.full(n,19)
            off,_ = cal.branches.pi.simulate(study,world,dates,0*code,"both",initial_pulse=False)
            for k in (0,4,8):
                picked = part.late.options(sub.program.to_numpy())[:,k]
                if k==4:
                    rules = {r:part.late.tree.Rule(-1,0.,k,k) for r in range(n)}
                    trace = part.late.replay(study,"calibration",world,code,np.full(n,parent),sub.program.to_numpy(),
                                             rules,sub[part.FIELDS].to_numpy())
                else:
                    trace = part.late.early.live(study,world,dates,code,np.full(n,parent),part.late.early.RULES[0],
                                chooser=lambda step,obs,log,base,candidate,accepted,rows:np.asarray(part.late.early.RULES)[picked[rows]])
                t = cal.STEP+3
                now = trace[:,t-1,1:].astype(np.float32).astype(float)
                last = trace[:,t-2,1:].astype(np.float32).astype(float)
                x = np.column_stack((now,now-last,.25*trace[:,t-1,0]))
                np.testing.assert_allclose(x,sub[part.FIELDS[:5]],atol=1e-8,rtol=0)
                for i,end in enumerate((95,120)):
                    base = cal.physical(off[:,:end])
                    np.testing.assert_allclose(base[:,0],vol[take,i],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(cal.physical(trace[:,:end])-base,cost[take,k,i],atol=1e-8,rtol=0)
                simulations+=1
            for stage in ("fit","check"):
                (day,member,routes,paths,neutral),_,_ = scalar_case(root,seed,stage,world)
                index = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
                rr = np.arange(len(day))
                fit = after.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(index)
                programs = fit.program.fillna(0).to_numpy(int)
                masks = routes[27+part.late.options(programs),rr[:,None]]
                src = cutoff.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(index)
                sub = log.query("seed==@seed and stage==@stage and world==@world")
                for (mode,source,horizon),g in sub.groupby(["mode","source","horizon"]):
                    rules = g.set_index(["day","member"]).loc[index]
                    eligible = cal.support.coverage(src.reset_index(),archive[mode],seed,source)
                    np.testing.assert_array_equal(eligible,rules.supported)
                    cols = rules.col.to_numpy(int)
                    left = np.ones(len(rr),bool)
                    free = cols>=0
                    left[free] = fit[part.FIELDS].to_numpy()[free,cols[free]]<=rules.threshold.to_numpy()[free]
                    tail = np.where(left,rules.left,rules.right).astype(int)
                    np.testing.assert_array_equal(tail,rules["tail"])
                    assert not tail[~eligible].any()
                    trace = paths[masks[rr,tail],rr]
                    rows = metrics.query("seed==@seed and stage==@stage and world==@world and mode==@mode and source==@source and horizon==@horizon")
                    for row in rows.itertuples():
                        base = integrate(neutral,row.end)
                        d = integrate(trace,row.end)-base
                        np.testing.assert_allclose(np.r_[d,-100*d[0]/base[0]],[row.air,row.nh,row.do,row.mean_nh,row.saving],atol=1e-8,rtol=0)
                        check_count+=1
    assert simulations==6*len(seeds) and check_count==metrics.seed.isin(seeds).sum()
    dest = HERE if seed_only is None else root/cal.PROJECT/f"s{seed_only}"
    pd.DataFrame(diversity).to_csv(dest/"physical_menus.csv",index=False)
    print(f"Verified {simulations} full-cohort direct rollouts and {check_count} witness endpoints")


if __name__=="__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:]==["collect"]:
        frame = pd.concat([part.read(root/cal.PROJECT/f"s{s}"/"physical_menus.csv") for s in range(10,15)])
        assert len(frame)==1200 and not frame.duplicated(["seed","world","day","member"]).any()
        frame.to_csv(HERE/"physical_menus.csv",index=False)
    else:
        verify(root,int(sys.argv[2]) if len(sys.argv)>2 else None)
