"""Check the step scale, date concentration and association with logged aeration."""
import numpy as np
from scipy.stats import spearmanr
from drift import ROOT, OUT, FITS

def main():
    for period in ("train","held","dev_raw"):
        preds=[]
        for fit in FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                steps=z["step"]
                if preds: np.testing.assert_array_equal(actual,steps[:,0,:,4])
                actual=steps[:,0,:,4]
                dates=z["day"]
                preds.append(steps[:,:,:,0])
        raw=np.stack(preds)
        pred=raw.mean(axis=(0,2))
        err=pred-actual
        rise=actual>.05
        local=err@(np.arange(47,0,-1)/47)
        with np.load(ROOT/f"e1122/{period}_0.npz") as z:
            np.testing.assert_array_equal(z["day"],dates)
            flow=z["zone"][:,48:95].sum(-1).mean(1)
        ix=np.argsort(local)
        print(period,"pred,actual,bias,ensemble MAE,member MAE, SD(signed ensemble residual)",
              pred.mean(),actual.mean(),err.mean(),abs(err).mean(),abs(raw-actual[None,:,None,:]).mean(),err.std())
        print("rise fraction/actual/pred",rise.mean(),actual[rise].mean(),pred[rise].mean())
        print("negative,median,mean excluding lowest 3,lowest five",sum(local<0),np.median(local),local[ix[3:]].mean(),dates[ix[:5]])
        print("logged air at action times Pearson,Spearman",np.corrcoef(flow,local)[0,1],spearmanr(flow,local).statistic)
if __name__=="__main__":
    main()
