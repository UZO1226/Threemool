"""Reconstruct predecision signals, support, mixture weights and physical scores."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e616 import verify as prior

P, A = prior.PC, prior.AC
KEY, ID = prior.KEY, prior.ID


def verify(root):
    log = pd.read_csv(HERE/"decisions.csv")
    coeff = pd.read_csv(HERE/"coefficients.csv").set_index(["cutoff","state","role"]).sort_index()
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(KEY+["method","end"])
    sensor = prior.part.read(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(KEY)
    old = pd.read_csv(prior.HERE/"decisions.csv").query("method=='plan'").groupby(KEY)
    training = []
    for key, record in log.groupby(KEY):
        (day, member, routes, paths, neutral), code, parent = prior.scalar_case(root, *key)
        seed, stage, world = key
        rr = np.arange(len(day))
        index = pd.MultiIndex.from_arrays([day, member], names=ID)
        programs = sensor.get_group(key).set_index(ID).reindex(index).program.fillna(0).to_numpy(int)
        masks = routes[27+prior.part.late.options(programs), rr[:,None]]
        previous = old.get_group(key).set_index(ID).reindex(index)
        actions = previous[A].fillna(0).to_numpy(int)
        physical = paths[masks[rr[:,None],actions],rr[:,None]]
        hist = paths[masks[:,0],rr]
        live = rr[code != 0]
        t = 14+6*((code[live]-1)//3)
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            first = f["actions"][0,live]
        gap = first[:,0]+first[:,1]-2*first[:,4]
        tag = np.where(gap==0,0,np.where(gap>0,1,3)+(hist[live,t,0]!=first[:,4]))
        change = np.zeros(len(rr))
        change[live] = hist[live,t,1].astype("f4").astype(float)-hist[live,t-1,1].astype("f4").astype(float)
        state = np.full(len(rr),-1)
        state[live] = parent[live]*10+2*tag+(change[live]>0)
        if stage == "fit":
            training.append(pd.DataFrame(dict(day=day,world=world,state=state,mag=abs(change))))
        for method, g in record.groupby("method"):
            ordered = g.set_index(ID).loc[index]
            np.testing.assert_array_equal(ordered.state, state)
            dates = pd.DatetimeIndex(day if stage=="fit" else np.repeat(min(day),len(day)))
            assert list(ordered.cutoff)==list((dates-pd.to_timedelta(dates.weekday,unit="D")).strftime("%Y-%m-%d"))
            if method in ("smooth","constant"):
                want = previous[P].fillna(0).to_numpy()
                want[code==0,0]=1
                for r in live:
                    row = ordered.iloc[r]
                    if row.local:
                        source = coeff.loc[row.cutoff,state[r]]
                        low, high = source.iloc[0][["low","high"]]
                        alpha = 0 if high==low else np.clip((abs(change[r])-low)/(high-low),0,1)
                        np.testing.assert_allclose(alpha,row.alpha,rtol=0,atol=1e-12)
                        want[r] = (source.loc["constant",P] if method=="constant" else
                                   (1-alpha)*source.loc["small",P]+alpha*source.loc["large",P])
            else:
                smooth = record[record.method=="smooth"].copy()
                smooth[P]=smooth.groupby(["day","state"])[P].transform("mean")
                want = smooth.set_index(ID).loc[index,P].to_numpy()
            np.testing.assert_allclose(want,ordered[P].to_numpy(),rtol=0,atol=1e-9)
            for end in prior.mixture.ENDS:
                base = prior.integrate(neutral,end)
                absolute = np.array([[prior.integrate(path[None],end) for path in row] for row in physical])
                diff = (want[:,:,None]*absolute).sum(axis=1).mean(axis=0)-base
                metric = metrics.loc[(*key,method,end)]
                np.testing.assert_allclose(metric[prior.COLS].to_numpy(float),diff,rtol=0,atol=1e-8)
                prior.check_values(diff[None],base,metric.to_frame().T)
    training = pd.concat(training)
    for cutoff, rows in log.groupby("cutoff"):
        past = training[pd.to_datetime(training.day)+pd.Timedelta(days=1)<pd.Timestamp(cutoff)]
        dates = sorted(set(past.day))
        assert (rows.days==(len(dates) if len(dates)>=2 else 0)).all()
        if len(dates)>=2:
            assert (rows.latest==max(dates)).all()
        for state, group in rows.groupby("state"):
            sel = past[past.state==state]
            support = state>=0 and all(sel.loc[sel.world==w,"day"].nunique()>=2 for w in prior.mixture.WORLDS)
            assert (group.local==support).all()
            if support:
                knots = coeff.loc[cutoff,state,"constant"]
                np.testing.assert_allclose(np.percentile(sel.mag,[10,90]),knots[["low","high"]].to_numpy(float),atol=1e-12)
                assert knots.dates=="|".join(dates)
    print(f"Verified {len(log)} decisions and {len(metrics.loc[metrics.index.get_level_values('method').isin(log.method.unique())])} endpoints")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
