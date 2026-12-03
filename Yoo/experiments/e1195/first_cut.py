"""Run F with and without permission to cut after its first request of the day."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1160"))
from transfer import METRICS, ROOT, stats

OUT = Path(os.environ.get("E1195_OUT", ROOT / "e1195"))
TABLES = Path(os.environ.get("E1195_TABLES", HERE))
MODES = ("full", "first", "matched_first_minus_full")


def daily(group, days):
    paths = []
    for fit in range(113101, 113109):
        with (np.load(ROOT / f"e1156/run_{group}_{fit}.npz") as lib,
              np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as f):
            assert lib["digest"] == f["digest"]
            np.testing.assert_array_equal(lib["day"], f["day"])
            mask = np.isin(lib["day"], days)
            np.testing.assert_array_equal(lib["day"][mask], days)
            ids = np.flatnonzero(mask.repeat(5))
            full = f["real"][0, 0, ids].astype(int)
            codes = np.stack([np.zeros_like(full), full, full & -full])
            outcomes = lib["library"][codes, ids]
            paths.append(outcomes.reshape(3, len(days), 5, 4).mean(2))
    return np.stack(paths)


def main():
    lock = json.loads((ROOT / "e1161/locked.json").read_text())
    p = min(lock[a]["partial"] for a in ("F", "H"))
    rows, archive, decisions = [], {}, {}
    with np.load(ROOT / "e1189/paths.npz") as ref:
        for group, period in [(3, "early"), (4, "late")]:
            days = ref[period + "_days"]
            runs = daily(group, days)
            np.testing.assert_allclose(runs[:,:2], ref[period + "_paths"][:,:2])
            avg = np.einsum("bd,adk->abk", stats.weights(days), runs.mean(0))
            delta = p * (avg[1:] - avg[0])
            delta[...,0] *= -100/avg[0,:,0]
            air = delta[:,:,0]
            valid = (air > 0).all(0)
            target = air.min(0)
            mix = np.full_like(air, np.nan)
            np.divide(target, air, where=valid, out=mix)
            matched = delta * mix[...,None]
            np.testing.assert_allclose(matched[0,valid,0], matched[1,valid,0], atol=1e-10)
            gap = matched[1]-matched[0]
            for name, curve in zip(MODES, [*delta, gap]):
                boot = curve[1:][np.isfinite(curve[1:]).all(-1)]
                bounds = np.quantile(boot, [.025,.975], axis=0) if len(boot) else np.full((2,4), np.nan)
                for k, metric in enumerate(METRICS):
                    rows.append([period,name,metric,curve[0,k],*bounds[:,k],len(boot)])
            decision = None
            if valid.all():
                decision = bool(np.quantile(gap[1:,1],.975) < 0 and (gap[0,2:] <= 1e-10).all())
            decisions[period] = dict(passed=decision, target_pct=float(target[0]) if valid[0] else None,
                valid_draws=int(valid[1:].sum()), first_reaches_one_pct=bool(air[1,0]>=1),
                matched_duty=(p*mix[:,0]).tolist() if valid[0] else None)
            archive[period+"_days"] = days
            archive[period+"_runs"] = runs
            archive[period+"_mix"] = mix
    verdict = dict(periods=decisions, repeated=all(v["passed"] is True for v in decisions.values())
                   if all(v["passed"] is not None for v in decisions.values()) else None)
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"first_cut.npz",**archive)
    table = pd.DataFrame(rows,columns=["period","mode","metric","point","lo","hi","valid_draws"])
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(table.to_string(index=False))
    print(verdict)


if __name__=="__main__":
    main()
