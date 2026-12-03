"""Recompute full-data point estimates using a scalar loop over eligible dates."""
from itertools import combinations
import numpy as np
import pandas as pd
from report import FITS, OUT, TABLES, TOL


def main():
    num = np.zeros((3,3))
    count = np.zeros(3, int)
    for fit in FITS:
        with np.load(OUT/f"fit_{fit}.npz") as z:
            mask = z["state"][:,:,0].reshape(6,27,5)==0
            scores = z["score"].reshape(6,27,5,3)
            effects = z["effect"].reshape(6,27,5,4)
        for j in range(6):
            for member in range(5):
                for i,k in combinations(np.flatnonzero(mask[j,:,member]),2):
                    dx = scores[j,i,member]-scores[j,k,member]
                    for m in range(3):
                        dy = effects[j,i,member,m+1]-effects[j,k,member,m+1]
                        if abs(dy)>TOL:
                            count[m] += 1
                            num[m] += np.where(abs(dx)<=TOL,.5,(dx>0)==(dy>0))
    table = pd.read_csv(TABLES/"concordance.csv")
    for i,(_,rows) in enumerate(table.groupby("metric",sort=False)):
        np.testing.assert_array_equal(rows.pairs.values,np.repeat(count[i],len(rows)))
        expected = num[i]/count[i] if count[i] else np.full(3,np.nan)
        np.testing.assert_allclose(expected,rows.estimate.values[:3],atol=1e-12)
    print("Scalar pair count and all score point estimates verified.")


if __name__ == "__main__":
    main()
