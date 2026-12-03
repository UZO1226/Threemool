"""Compare allocating a frozen rule by morning NH4 with date-independent mixing."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.environ.get("E1129_OUT", ROOT / "e1129"))
FITS = (198, 1, 2, 3, 4, 5, 6)
spec = importlib.util.spec_from_file_location("paired_dates", HERE.parent / "e1121/report.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def compare(weights, delta, base_air, assigned):
    """Inputs are date-specific net volume saved, concentration and two exceedance times."""
    all_days = weights @ delta
    targeted = weights @ (delta * assigned[:, None])
    valid = (all_days[:, 0] > 0) & (targeted[:, 0] >= 0) & (targeted[:, 0] <= all_days[:, 0])
    mix = np.divide(targeted[:, 0], all_days[:, 0], out=np.full(len(weights), np.nan), where=valid)
    comparator = mix[:, None] * all_days
    np.testing.assert_allclose(targeted[valid, 0], comparator[valid, 0], atol=1e-8)
    fraction = weights @ assigned.astype(float)
    volume = weights @ base_air
    return {
        "saving_pct": 100 * targeted[:, 0] / volume, "target_nh": targeted[:, 1],
        "target_nh_minutes": targeted[:, 2], "target_do_minutes": targeted[:, 3],
        "mix": mix, "same_air_nh": comparator[:, 1], "gain": comparator[:, 1] - targeted[:, 1],
        "same_air_nh_minutes": comparator[:, 2], "same_air_do_minutes": comparator[:, 3],
        "same_days_saving_pct": 100 * fraction * all_days[:, 0] / volume,
        "same_days_nh": fraction * all_days[:, 1]
    }


def run():
    # Constant cost per cubic metre implies zero gain at equal air, including unequal day savings.
    toy = np.array([[2., .2, 0., 1.], [4., .4, 2., 0.]])
    np.testing.assert_allclose(compare(np.array([[.5,.5]]), toy, [20,20], np.array([True,False]))["gain"], 0, atol=1e-12)
    cuts = json.loads((HERE.parent / "e1128/cutoffs.json").read_text())["cutoffs"]
    frame = pd.read_pickle(ROOT / "e139/main/prefix108/prepared/data.pkl")["data"]
    with np.load(ROOT / "e1112/train.npz") as z:
        days = z["day"]
    morning = np.array([frame.loc[str(day)].nh4.iloc[0] for day in days])
    np.testing.assert_array_equal(cuts, np.quantile(morning, [1/3, 2/3]))
    band = np.searchsorted(cuts, morning)
    np.testing.assert_array_equal(np.bincount(band), [27,27,27])
    rows, ratios, fits, durations = [], [], [], []
    for fit in FITS:
        with np.load(OUT / f"train_{fit}.npz") as z:
            np.testing.assert_array_equal(z["day"], days)
            np.testing.assert_array_equal(z["arm"], ["B","N","L"])
            np.testing.assert_array_equal(z["q"], [0,25,20])
            trace = z["trace"].reshape(3,81,5,95,3)
            air, nh, do = np.moveaxis(trace, -1, 0)
            fields = [air.sum(-1)/4, nh.mean(-1), (nh>4).sum(-1)*15, (do>2).sum(-1)*15]
            fits.append(np.stack(fields, axis=-1).mean(2))
            durations.append((z["longest"].reshape(3,81,5)>35).mean(2))
    data = np.mean(fits, axis=0)
    long = np.mean(durations, axis=0)
    weights = paired.weights(days)
    decisions = {}
    for arm, name in enumerate(("N25","L20"), 1):
        delta = data[arm] - data[0]
        delta[:, 0] *= -1
        for g in range(3):
            ids = band == g
            v, c = delta[ids, :2].mean(0)
            ratios.append([name,g+1,ids.sum(),v,c,1000*c/v if v>0 else np.nan])
        for groups in (1,2):
            assigned = band < groups
            stats = compare(weights, delta, data[0,:,0], assigned)
            stats["over35_given_assigned"] = (weights @ (assigned * long[arm])) / (weights @ assigned)
            for key, values in stats.items():
                rows.append([name,groups,key,*paired.summary(values)])
            gain,lo,hi,n = paired.summary(stats["gain"])
            meets = (stats["saving_pct"][0] >= 1 and stats["target_nh"][0] <= .05 and
                     stats["target_nh_minutes"][0] <= 1860/432 and stats["target_do_minutes"][0] <= 720/432)
            verdict = "incomplete" if n<399 else "gain" if lo>0 else "worse" if hi<0 else "inconclusive"
            denom = stats["same_air_nh"][0]
            decisions[f"{name}_{groups}"] = dict(verdict=verdict, meets_limits=bool(meets),
                       relative_gain=float(gain/denom) if denom>0 else None)
    pd.DataFrame(rows, columns=["rule","low_bands","metric","point","lo","hi","draws"]).to_csv(HERE/"results.csv", index=False)
    pd.DataFrame(ratios, columns=["rule","band","days","saved_m3","nh","nh_per_1000_m3"]).to_csv(HERE/"bands.csv", index=False)
    (HERE/"verdict.json").write_text(json.dumps(decisions, indent=2, allow_nan=False)+"\n")
    print(json.dumps(decisions))


if __name__ == "__main__":
    run()
