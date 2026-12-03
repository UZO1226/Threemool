"""Compare score scales and retrospective equal-FPR sensitivity on eligible windows."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from alarm import OUT, support


def main():
    with np.load(OUT/"alarms.npz") as z:
        for p in (108,148):
            x,keep,y,alarms,days = (z[f"d{p}_{k}"] for k in ("scores","eligible","event","alarm","days"))
            neg=x[keep & ~y]
            print(p,"negative medians and q90",np.quantile(neg,[.5,.9],axis=0).round(4))
            ranks=[spearmanr(x[keep,0],x[keep,j]).statistic for j in (1,2)]
            print("spearman do,air",ranks,"alarm agreement",np.mean(alarms[keep,0]==alarms[keep,1]),
                  "training threshold ties",(neg==z["thresholds"]).sum(0))
            if p==108:
                time_rate=(keep & y).sum(0)/keep.sum(0)
        print("time-only AUC",roc_auc_score(y[keep],np.broadcast_to(time_rate,y.shape)[keep]))
        print("incident days",days[(keep & y).any(1)])
        weights=support.stats.weights(days)
        for budget in (.10,.18,.36):
            cut=np.sort(neg,axis=0)[::-1][int(len(neg)*budget)]
            alarm=x>cut
            tp=(alarm & (keep & y)[...,None]).sum(1)
            fp=(alarm & (keep & ~y)[...,None]).sum((0,1))
            recalls=100*(weights@tp)/(weights@(keep & y).sum(1))[:,None]
            delta=recalls[:,[0]]-recalls[:,1:]
            print(budget,"tp/fp",tp.sum(0),fp,"cut",cut.round(4),
                  "delta, intervals",delta[0].round(2),np.percentile(delta[1:],[2.5,97.5],axis=0).round(2),
                  "more/fewer days vs DO",sum(tp[:,0]>tp[:,1]),sum(tp[:,0]<tp[:,1]))
if __name__=="__main__":
    main()
