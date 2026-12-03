"""Pair every selected swap with each compatible sibling's own baseline."""
import numpy as np
from exchange import FITS, ROOT


def main():
    with np.load(ROOT / "e1190/exchange.npz") as z:
        for group, name in [(3, "early"), (4, "late")]:
            days = z[name + "_days"]
            selected, moved, matched, single, targets = [], [], [], [], []
            population = []
            for i, fit in enumerate(FITS):
                with np.load(ROOT / f"e1156/run_{group}_{fit}.npz") as lib:
                    ids = np.flatnonzero(np.repeat(np.isin(lib["day"], days), 5))
                    data = lib["library"][:, ids].reshape(64, len(days), 5, 4)
                original, best = z[name + "_schedules"][i, :2]
                population.extend(original.ravel())
                single.append((data[1 << np.arange(6)] - data[0]).mean((1, 2)))
                for day, member in zip(*np.nonzero(original != best)):
                    start, end = original[day, member], best[day, member]
                    off, on = start & ~end, end & ~start
                    targets.append(int(on).bit_length())
                    own = data[end,day,member] - data[start,day,member]
                    selected.append(own)
                    for other, code in enumerate(original[day]):
                        if other != member and (off & code) and not (on & code):
                            new = (code ^ off) | on
                            moved.append(data[new,day,other] - data[code,day,other])
                            matched.append(own)
            a, b, c = map(np.array, (selected, moved, matched))
            print(name, "own N mean", len(a), a.mean(0), "transfer N mean", len(b), b.mean(0))
            print("source, same weights", c.mean(0), "saving freq", (b[:,0]<0).mean(),
                  "any quality loss", np.any(b[:,1:]>1e-10,axis=1).mean())
            print("single windows change in air and NH4", np.mean(single,axis=0)[:,:2])
            print("target counts", np.bincount(targets,minlength=7)[1:],
                  "constant schedules", np.sum(np.array(population)==0), np.sum(np.array(population)==63))

if __name__ == "__main__":
    main()
