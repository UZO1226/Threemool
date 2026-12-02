"""Recompute the published source comparison from archived runs before transporting 002."""
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


def verify(root):
    upstream = "63f7795ab6e8bd8f503369bc832207f501438dd3:Yoo/experiments/e250/evaluation.csv"
    text = subprocess.check_output(["git", "show", upstream], cwd=Path(__file__).resolve().parent, text=True)
    report = pd.read_csv(StringIO(text), dtype={"code":str})
    source = root / "e250"
    assert json.loads((source / "selection.json").read_text()) == {"objective":"002", "operating":"002"}
    for world in ("raw","refit"):
        result = []
        for draw in range(24401,24409):
            with np.load(source/f"{world}_dev_{draw}.npz") as f:
                assert list(f["codes"])==["002","012","111"]
                np.testing.assert_array_equal(f["member"], np.tile(np.arange(5),34))
                np.testing.assert_array_equal(f["actions"][0,:,0], 0)
                np.testing.assert_array_equal(f["actions"][2], 1)
                raw = f["metrics"]
                delta = raw - raw[2]
                delta[:,:,0] = 100*(1-raw[:,:,0]/raw[2,:,0])
                result.append(delta)
        selected = np.stack(result).mean(axis=(0,2))
        for i, role in enumerate(("objective","reference","neutral")):
            row = report[(report.world==world)&(report["mode"]=="jitter")&(report.role==role)]
            expected = row[["save_pct","nh","nh_min","do_min"]].to_numpy().reshape(4)
            np.testing.assert_allclose(selected[i], expected, rtol=0, atol=1e-10)
        print(world, selected[0].round(5).tolist())


if __name__=="__main__":
    verify(Path(sys.argv[1]))
