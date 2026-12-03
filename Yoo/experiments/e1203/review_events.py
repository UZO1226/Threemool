"""Audit persistence, concentrated errors and discrimination from the scored records."""
import numpy as np
from sklearn.metrics import roc_auc_score
from forecast import CASES, OUT


def main():
    for period,fit in CASES:
        with np.load(OUT/f"d{period}_fit{fit}.npz") as z:
            do = z["truth"][...,1]
            previous = z["simple"][2,...,1]
            pred = z["pred"][...,1]
            x = z["x"]
            days = z["days"]
        any_do = do>0
        score = pred.mean(0)
        daily = ((pred-do)**2).mean((0,2))-((previous-do)**2).mean(1)
        order = np.argsort(daily)[::-1]
        top = np.argsort(do.sum(1))[::-1][:3]
        print(period,fit,"days positive",any_do.any(1).sum(),"top three by minutes",days[top],do[top].sum()/do.sum())
        print("continuation numerator/denominator",(any_do & (previous>0)).sum(),(previous>0).sum())
        print("largest contributions to overall gap",list(zip(days[order[:3]],(daily[order[:3]]/len(days)).round(3))),
              "after dropping three",daily[order[3:]].mean(),"negative days",sum(daily<0))
        full = score[do==60]
        print("full windows count mean peak",len(full),full.mean() if len(full) else None,
              full.max() if len(full) else None,"overall peak",score.max())
        print("AUC regression currentDO previousMinutes currentAir previousAir",
              [round(roc_auc_score(any_do.ravel(),s.ravel()),4) for s in
               (score,x[...,2:5].max(-1),previous,x[...,11],x[...,10])])
if __name__=="__main__":
    main()
