"""Reproduce the archived zero-error results and solve the bounded LP independently."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sensitivity import HERE, LIMITS, OUT, PAIRS, TABLES

def main():
    result=pd.read_csv(TABLES/"summary.csv").set_index(["budget","pair","metric"])
    original_n=pd.read_csv(HERE.parent/"e1132/concentration.csv").set_index("budget")
    original_f=pd.read_csv(HERE.parent/"e1131/contrasts.csv").query("group=='new'").set_index(["budget","reference"])
    for budget in LIMITS:
        with np.load(OUT/f"budget_{budget:g}.npz") as z:
            s=z["score"]; volume=z["weighted_volume"]
            for p,(a,c) in enumerate(PAIRS):
                old=original_n.loc[budget] if a=="U" else original_f.loc[(budget,a)]
                summary=result.loc[(budget,a+"-"+c,"gap")]
                np.testing.assert_allclose(summary.values,old[["point","lo","hi","valid"]].values.astype(float),atol=1e-10)
                for i in (0,1,100,399):
                    if not np.isfinite(s[i,p]).all():continue
                    gap,k=s[i,p,:2]
                    x=volume[i,p]
                    for coef,target in ((x.sum(0),s[i,p,6]),(x.ravel(),s[i,p,7])):
                        answer=linprog(coef,bounds=(-k,k),method="highs")
                        assert answer.success
                        np.testing.assert_allclose(gap+answer.fun,target,atol=1e-10)
                    np.testing.assert_allclose(x.sum(),0,atol=1e-10)
                    np.testing.assert_allclose(gap-s[i,p,5]*abs(x).sum()*np.sign(gap),0,atol=1e-10)
    print("All six original contrasts and bootstrap intervals reproduced; independent box LP and zero-crossing checks passed.")

if __name__=="__main__":
    main()
