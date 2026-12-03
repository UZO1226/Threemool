"""Estimate matched-air quality changes using paired calendar blocks."""
import importlib.util
import json

import numpy as np
import pandas as pd

from forecast import FITS,HERE,MODES,QS,RAW,ROOT,TABLES,base,split

spec=importlib.util.spec_from_file_location("date_stats",HERE.parent/"e1121/report.py")
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
ARMS=("N",*MODES)
BUDGETS=(1.,1.5)


def collect():
    by_fit=[]
    for fit in FITS:
        folds=[]
        with np.load(ROOT/f"e1144/controls_{fit}.npz") as c:
            all_n=c["curves"]
            for fold in range(3):
                days,_,_,held=split(fold)
                np.testing.assert_array_equal(days,c["day"])
                value=[all_n[fold][:,held].mean(2)]
                for mode in MODES:
                    with np.load(RAW/f"eval_{fit}_{fold}_{mode}.npz") as z:
                        np.testing.assert_array_equal(z["day"],days[held])
                        value.append(z["metrics"].reshape(len(QS),len(held),5,4).mean(2))
                folds.append(np.concatenate(value))
        by_fit.append(np.concatenate(folds,axis=1))
    return days,np.mean(by_fit,axis=0)


def summarize():
    days,panel=collect()
    matched=[];gains=[];settings=[];cells=[]
    for group,idx in [("all",np.arange(81))]+[(str(i+1),s) for i,s in enumerate(np.array_split(np.arange(81),3))]:
        raw=np.einsum("bd,rdk->brk",stats.weights(days[idx]),panel[:,idx])
        change=raw-raw[:,:1]
        change[:,:,0]*=-100/raw[:,0,0,None]
        at={}
        for i,arm in enumerate(ARMS):
            curve=change[:,1+5*i:6+5*i]
            for j,q in enumerate(QS):
                settings.append([group,arm,q,*curve[0,j]])
            for b in BUDGETS:
                at[arm,b]=stats.crossing(curve,b)
                for k,metric in enumerate(stats.METRICS):
                    matched.append([group,arm,b,metric,*stats.summary(at[arm,b][:,k])])
        for mode in MODES:
            for b in BUDGETS:
                dif=at["N",b]-at[mode,b]
                summaries=[stats.summary(dif[:,k]) for k in range(1,4)]
                for metric,s in zip(stats.METRICS[1:],summaries):
                    gains.append([group,mode,b,metric,*s])
                if group=="all":
                    pt=at[mode,b][0]
                    supported=[bool(s[1]>0 and s[3]==399 and np.isfinite(s[0])) for s in summaries[:2]]
                    ok=bool(np.isfinite(pt).all() and np.all(pt[1:]<=stats.LIMIT))
                    cells.append(dict(mode=mode,budget=b,common_draws=summaries[0][3],mean_NH=supported[0],
                                      minutes_NH=supported[1],both=all(supported),within_limits=ok,
                                      joint=bool(all(supported) and ok and dif[0,3]>=0)))
    TABLES.mkdir(exist_ok=True,parents=True)
    cols=["block","arm","budget","metric","point","lo","hi","valid"]
    pd.DataFrame(matched,columns=cols).to_csv(TABLES/"matched.csv",index=False)
    pd.DataFrame(gains,columns=cols).to_csv(TABLES/"gains.csv",index=False)
    pd.DataFrame(settings,columns=["block","arm","q",*stats.METRICS]).to_csv(TABLES/"settings.csv",index=False)
    both={m:all(c["both"] for c in cells if c["mode"]==m) for m in MODES}
    verdict=dict(two_budgets=both,cells=cells,masked_support=any(both[m] for m in MODES[1:]))
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(verdict,flush=True)

if __name__=="__main__":
    summarize()
