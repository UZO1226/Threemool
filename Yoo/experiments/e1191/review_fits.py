"""Verify fold-specific savings and the conditional risk among changed schedules."""
import json
import numpy as np
from transfer_check import ROOT, FITS, libraries


def main():
    p = json.loads((ROOT / "e1161/locked.json").read_text())["H"]["partial"]
    with np.load(ROOT / "e1191/transfer.npz") as z:
        for group, period in ((3, "early"), (4, "late")):
            days = z[period + "_days"]
            data, anchors = libraries(group, days)
            picks = z[period + "_schedules"]
            delta = z[period + "_delta"]
            for i, fit in enumerate(FITS):
                for m in range(5):
                    selected = data[i, m][picks[i, m], np.arange(len(days))]
                    np.testing.assert_allclose(selected-selected[:1], delta[i,m])
            neutral = data[:,:,0,:,0].mean((1,2))
            chosen = delta[:,:,3]
            changed = picks[:,:,3] != anchors
            print(period, "fit savings", -100*p*chosen[...,0].mean((1,2))/neutral,
                  "NH4", p*chosen[...,1].mean((1,2)))
            print("retained", chosen[...,0].mean()/delta[:,:,1,:,0].mean(),
                  "same choice", (picks[:,:,1] == picks[:,:,3]).mean(),
                  "changes", changed.sum(), "quality increases", (chosen[changed,1:] > 1e-10).any(-1).sum(),
                  "lower air", (chosen[changed,0]<0).mean())
if __name__ == "__main__":
    main()
