"""Match net daily air, preserving date pairs and accounting for offsetting air."""
import importlib.util
import json
import numpy as np
import pandas as pd

from depth import HERE, OUT, base, prior

spec = importlib.util.spec_from_file_location("e1121_report", HERE.parent / "e1121/report.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

FIELDS = [*reference.METRICS, "lower_air_m3", "higher_air_m3"]


def outcomes(trace, baseline):
    metrics = base.metrics(trace)
    diff = (trace[..., 0] - baseline[None, ..., 0]) * .25
    lower = np.maximum(-diff, 0).sum(-1)
    higher = np.maximum(diff, 0).sum(-1)
    np.testing.assert_allclose(higher-lower, metrics[..., 0]-base.metrics(baseline)[None, :, 0], atol=1e-8)
    return np.concatenate([metrics, lower[..., None], higher[..., None]], axis=-1)


def match(curve, budget):
    # Reuse the registered four-column interpolation for both outcome groups.
    main = reference.crossing(curve[:, :, :4], budget)
    extra = reference.crossing(curve[:, :, [0, 4, 5, 1]], budget)
    return np.column_stack([main, extra[:, 1:3]])


def analyze():
    matches, comparisons, points, fits = [], [], [], []
    record = {}
    chk = pd.read_csv(HERE.parent / "e1121/matched.csv")
    for period in base.CONDITIONS:
        daily = []
        for fit in prior.FITS:
            with np.load(prior.OUT / f"{period}_{fit}.npz") as old, np.load(OUT / f"{period}_{fit}.npz") as new:
                dates = new["day"]
                np.testing.assert_array_equal(dates, old["day"])
                which = old["arm"] == "N"
                ref_trace = old["trace"][which]
                trace = new["trace"]
                arms = np.r_[new["arm"], old["arm"][which]]
                setting = np.r_[new["depth"], old["q"][which]]
                last = np.r_[new["last"], old["last"][which]]
                v = np.concatenate([outcomes(tr, trace[0]) for tr in (trace, ref_trace)])
                v = v.reshape(len(arms), len(dates), 5, len(FIELDS)).mean(2)
                if fit != 0:
                    daily.append(v)
                per_fit = v.mean(1)-v[0].mean(0)
                per_fit[:, 0] *= -100 / v[0, :, 0].mean()
                for i in range(len(arms)):
                    fits.append([period,fit,arms[i],setting[i],last[i],*per_fit[i]])
        w = reference.weights(dates)
        values = np.einsum("bd,rdk->brk", w, np.mean(daily, axis=0))
        d = values - values[:, :1]
        d[:, :, 0] *= -100 / values[:, 0, 0, None]
        for i in range(len(arms)):
            for j, field in enumerate(FIELDS):
                points.append([period,last[i],arms[i],setting[i],field,*reference.summary(d[:, i, j])])
        for flag in (False, True):
            for budget in reference.BUDGETS:
                lines = {}
                for arm in ("U", "T", "N"):
                    idx = np.flatnonzero((arms == arm) & (last == flag))
                    assert (np.diff(setting[idx]) > 0).all()
                    v = lines[arm] = match(d[:, idx], budget)
                    passes = bool(np.isfinite(v[0, 0]) and (v[0, 1:4] <= reference.LIMIT).all())
                    ratio = np.divide(v[:, 5],v[:, 4],out=np.full(len(v), np.nan),where=v[:, 4]>0)
                    for field, col in zip([*FIELDS,"offset_fraction"], [*v.T,ratio]):
                        stats = reference.summary(col)
                        matches.append([period,flag,budget,arm,field,*stats,passes])
                        if arm == "N" and field in reference.METRICS:
                            src = chk[(chk.period==period)&(chk["last"]==flag)&(chk.budget==budget)&(chk.arm==arm)&(chk.metric==field)]
                            np.testing.assert_allclose(stats,src[["point","lo","hi","valid"]].iloc[0].to_numpy(float),equal_nan=True,atol=1e-9)
                for arm in ("U", "T"):
                    stats = reference.summary(lines["N"][:, 1]-lines[arm][:, 1])
                    comparisons.append([period,flag,budget,arm,*stats])
                    if arm == "U" and flag:
                        record[period,budget] = stats
    stat = ["point","lo","hi","valid"]
    for file,rows,cols in [
        ("matched",matches,["period","last","budget","arm","metric",*stat,"pass"]),
        ("curves",points,["period","last","arm","setting","metric",*stat]),
        ("fits",fits,["period","fit","arm","setting","last",*FIELDS]),
        ("contrasts",comparisons,["period","last","budget","arm",*stat])]:
        pd.DataFrame(rows,columns=cols).to_csv(HERE/f"{file}.csv",index=False)
    wins,losses,eligible = [],[],[]
    for b in reference.BUDGETS:
        late,early = record["dev_raw",b],record["held",b]
        if late[3]==early[3]==399 and np.isfinite([late[0],early[0]]).all():
            eligible.append(b)
            if late[1]>0 and early[2]>=0: wins.append(b)
            if late[2]<0 and early[1]<=0: losses.append(b)
    decision = dict(eligible=eligible,shallow_favored=wins,concentrated_favored=losses,
                    shallow_candidate=len(wins)>=2,concentrated_candidate=len(losses)>=2)
    (HERE/"verdict.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__ == "__main__":
    analyze()
