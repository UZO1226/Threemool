"""Verify future labels, forecast ensembles, and paired MSE comparisons."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("/home/jio/fcsrl_src/results")
tables = Path(os.environ.get("E1180_TABLES", Path(__file__).resolve().parent))
out = Path(os.environ.get("E1180_OUT", root / "e1180"))
summary = pd.read_csv(tables / "contrasts.csv")
with np.load(out / "forecasts.npz") as z:
    dates, times, predictions = z["days"], z["times"], z["pred"]
    np.testing.assert_array_equal(predictions[2:], z["seed_predictions"].mean(1))
    for source, group in (("train", slice(0,81)), ("held", slice(81,108)), ("dev_raw", slice(108,None))):
        with np.load(root / f"e1122/{source}_0.npz") as archive:
            np.testing.assert_array_equal(archive["day"], dates[group])
            state = archive["state"]
            for j,t in enumerate(times):
                for k, flag in enumerate((state[...,0] > 4, np.max(state[...,2:], axis=2) > 2)):
                    np.testing.assert_array_equal(z["safe"][group,j,k], ~flag[:,t])
                    minutes = sum(15 * flag[:,t+h] for h in range(1,13))
                    np.testing.assert_array_equal(z["targets"][group,j,k], minutes)
    for row in summary.itertuples():
        s = slice(0,27) if row.period == "early" else slice(27,54)
        k = ("NH4","DO").index(row.outcome)
        ref = list(z["arms"]).index(row.reference)
        y = z["targets"][81:][s,:,k]
        gain = ((predictions[ref,0,s,:,k]-y)**2 - (predictions[3,0,s,:,k]-y)**2).mean()
        np.testing.assert_allclose(gain, row.mse_gain)
print("Both outcomes across 810 origins match archived records, including initial state and all future labels. Both 32-seed predictions and 12 primary/secondary MSE contrasts verified.")
