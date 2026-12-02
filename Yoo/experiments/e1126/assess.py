"""Summarize same-state clipping and date-paired operating curves."""
import importlib.util
import json
import numpy as np
import pandas as pd
from replay import HERE,OUT,prior,base,longest

spec = importlib.util.spec_from_file_location("e1121_report",HERE.parent/"e1121/report.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
BUDGETS = np.arange(1.,10.1,.5)


def evaluate():
    matched,contrasts,settings,support = [],[],[],[]
    decisions = {}
    archive = pd.read_csv(HERE.parent/"e1121/matched.csv")
    for period in base.CONDITIONS:
        runs = []
        accounting = []
        for fit in prior.FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                trace,nom,bound = z["trace"],z["neutral"],z["bound"]
                dates,arms,qs,last = z["day"],z["arm"],z["q"],z["last"]
                flow = trace[...,0]
                use = np.pad(np.repeat(z["actions"],12,axis=-1),((0,0),(0,0),(0,11)))
                actual_cut = 100*(1-flow/nom)
                on_floor = np.isclose(flow,bound,rtol=0,atol=1e-8)
                rec_max = z["record_longest"].max()
                peak = longest(on_floor)
                # Sum enough statistics to weight steps equally for conditional rates.
                acct = np.column_stack([use.sum((1,2)), (actual_cut*use).sum((1,2)),
                    (use&on_floor).sum((1,2)),(use&(actual_cut<9.5)).sum((1,2)),
                    peak.mean(1),(peak>rec_max).mean(1),peak.max(1)])
                if fit!=0:
                    runs.append(base.metrics(trace).reshape(len(arms),len(dates),5,4).mean(2))
                    accounting.append(acct)
                observed = z["record_longest"]
        data = np.einsum("bd,rdm->brm",ref.weights(dates),np.mean(runs,axis=0))
        diff = data-data[:,:1]
        diff[:,:,0] *= -100/data[:,0,0,None]
        counts = np.mean(accounting,axis=0)
        for i in range(1,len(arms)):
            eligible,total,clip,short,mean_peak,over,_ = counts[i]
            support.append([period,last[i],arms[i],qs[i],int(round(eligible*len(runs))),
                total/eligible,clip/eligible,short/eligible,mean_peak,over,np.max(accounting,axis=0)[i,-1],
                np.median(observed),rec_max])
            settings.append([period,last[i],arms[i],qs[i],*diff[0,i]])
        for flag in (True,False):
            best = {"N":None,"L":None}
            for budget in BUDGETS:
                values = {}
                for arm in ("L","N"):
                    idx = np.flatnonzero((arms==arm)&(last==flag))
                    np.testing.assert_array_equal(qs[idx],prior.QUANTILES)
                    v = values[arm] = ref.crossing(diff[:,idx],budget)
                    valid = bool(np.isfinite(v[0,0]) and np.all(v[0,1:]<=ref.LIMIT))
                    for k,metric in enumerate(ref.METRICS):
                        stat = ref.summary(v[:,k])
                        matched.append([period,flag,arm,budget,metric,*stat,valid])
                        if arm=="N" and budget in ref.BUDGETS:
                            row=archive[(archive.period==period)&(archive["last"]==flag)&(archive.arm=="N")&(archive.budget==budget)&(archive.metric==metric)]
                            np.testing.assert_allclose(stat,row[["point","lo","hi","valid"]].iloc[0].to_numpy(float),equal_nan=True,atol=1e-10)
                    if valid:
                        nh=ref.summary(v[:,1])
                        best[arm]=dict(budget=budget,nh_hi=nh[2],draws=nh[3])
                for k,metric in enumerate(ref.METRICS[1:],start=1):
                    contrasts.append([period,flag,budget,metric,*ref.summary(values["L"][:,k]-values["N"][:,k])])
            gap=best["L"]["budget"]-best["N"]["budget"] if all(best.values()) else None
            decisions[f"{period}_last_{int(flag)}"]=dict(maxima=best,gap=gap,
                candidate=bool(gap is not None and gap>=1 and best["L"]["nh_hi"]<.05 and best["L"]["draws"]==399))
    stat=["point","lo","hi","draws"]
    for name,rows,columns in [
        ("matched",matched,["period","last","arm","budget","metric",*stat,"pass"]),
        ("contrasts",contrasts,["period","last","budget","metric",*stat]),
        ("settings",settings,["period","last","arm","q",*ref.METRICS]),
        ("support",support,["period","last","arm","q","cut_steps","mean_cut_pct","floor_fraction","below_9_5_fraction","mean_longest","over_record_fraction","max_longest","record_median","record_max"])]:
        pd.DataFrame(rows,columns=columns).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"verdict.json").write_text(json.dumps(decisions,indent=2)+"\n")
    print(json.dumps(decisions,indent=2))


if __name__=="__main__":
    evaluate()
