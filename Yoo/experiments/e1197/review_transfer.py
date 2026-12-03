"""Check the retrospective within-period residual relationships in the archived forecasts."""
import numpy as np
from nitrate import OUT

with np.load(OUT/"predictions.npz") as z:
    error = z["truth"] - z["sim"]
    for name, sl in [("fit",slice(0,21)),("evaluation",slice(21,None))]:
        mid = error[sl,0]
        y = error[sl,1,0]
        print(name, "means (NH4 mid, end)",mid[:,0].mean(),y.mean(),
              "Pearson (NH4, NO3)",*[np.corrcoef(col,y)[0,1] for col in mid.T],
              "NH4 slope",np.cov(mid[:,0],y)[0,1]/np.var(mid[:,0],ddof=1),
              "MAE (constant, NH4, both)",abs(z["pred"][sl,2:]-z["truth"][sl,1,0,None]).mean(0))
