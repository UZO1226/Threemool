"""Recompute member spread, measurement error and persistence correlations."""
import numpy as np
from envelope import ROOT, two_metrics

def main():
    with np.load(ROOT / "e1192/envelope.npz") as saved:
        for period, label in (("early","held"),("late","dev_raw")):
            days = saved[period + "_days"]
            paths = []
            for fit in range(113101,113109):
                with np.load(ROOT / f"e1170/{label}_{fit}.npz") as z:
                    keep = np.isin(z["day"], days)
                    np.testing.assert_array_equal(days,z["day"][keep])
                    truth, noon = [two_metrics(z["truth"][keep, t]).astype(float) for t in (60,48)]
                    paths.append(two_metrics(z["full"][keep,:,11]))
            cube = np.stack(paths).astype(float)
            np.testing.assert_array_equal(cube, saved[period + "_pred"])
            np.testing.assert_array_equal(truth, saved[period + "_truth"])
            pred = cube.mean((0,2))
            lo,hi = cube.min((0,2)),cube.max((0,2))
            print(period,"means observed, model",truth.mean(0),pred.mean(0),"RMSE",np.sqrt(((truth-pred)**2).mean(0)))
            print("sd total, between fit, within fit",cube.std((0,2)).mean(0),
                  cube.mean(2).std(0).mean(0),cube.std(2).mean((0,1)),"mean range",(hi-lo).mean(0))
            print("above, below, inside",(truth>hi).sum(0),(truth<lo).sum(0),((lo<=truth)&(truth<=hi)).sum(0))
            for name,vals in (("forecast",pred),("noon",noon)):
                print(name,"correlation",[np.corrcoef(vals[:,i],truth[:,i])[0,1] for i in (0,1)])

if __name__ == "__main__":
    main()
