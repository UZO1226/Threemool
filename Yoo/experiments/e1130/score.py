"""Score day-paired NH4 endpoint errors using e1122 origins and ensemble convention."""
import json
import numpy as np
import pandas as pd
from smooth import HERE, OUT, ROOT, START, KINDS


def intervals(dates, values):
    offset = (dates.astype("datetime64[D]")-np.datetime64(dates[0])).astype(int)
    length = offset[-1]+1
    rng = np.random.default_rng(1122)
    starts = rng.integers(length, size=(399, (length+3)//4, 1))
    blocks = ((starts+np.arange(4))%length).reshape(399,-1)[:,:length]
    counts = np.stack([np.bincount(b,minlength=length)[offset] for b in blocks])
    return [values.mean(), *np.quantile((counts@values)/counts.sum(1), [.025,.975])]


def run():
    reference = pd.read_csv(HERE.parent/"e1122/summary.csv").query("period=='dev_raw'").set_index(["horizon","metric"])
    paths = {key:[] for key in ("tree", *KINDS)}
    for fit, tid in enumerate((0,198,1,2,3,4,5,6)):
        with np.load(ROOT/f"e1122/dev_raw_{tid}.npz") as tree, np.load(OUT/f"fit_{fit}.npz") as smooth:
            days, state = tree["day"], tree["state"][:,:,0]
            np.testing.assert_array_equal(days, smooth["day"])
            paths["tree"].append(tree["recorded"].mean(axis=2))
            for key in KINDS:
                paths[key].append(smooth[key][...,0].mean(axis=0))
    results, byfit, perday = [], [], []
    passed = {key:[] for key in KINDS}
    for h in [12,24]:
        label = f"{h//4}h"
        truth = state[:,START+h]
        errors = {"persistence":np.abs(state[:,START]-truth).mean(axis=1)}
        for name, bank in paths.items():
            endpoints = np.asarray(bank)[:,:,:,h-1]
            errors[name] = np.abs(endpoints.mean(axis=0)-truth).mean(axis=1)
            for i, error in enumerate(np.abs(endpoints-truth).mean(axis=2)):
                byfit.append([label,name,(0,198,1,2,3,4,5,6)[i] if name=="tree" else i,*intervals(days,error)])
        for name, err in errors.items():
            values = intervals(days,err)
            results.append([label,name,"mae",*values])
            perday.extend([label,name,str(d),v] for d,v in zip(days,err))
            if name in ("persistence","tree"):
                key = "persistence" if name=="persistence" else "recorded"
                np.testing.assert_allclose(values,reference.loc[(label,key),["mean","lo","hi"]].to_numpy(float),atol=1e-10)
            if name in KINDS:
                delta = intervals(days,errors["persistence"]-err)
                results.append([label,name,"persistence_minus_model",*delta])
                results.append([label,name,"model_minus_tree",*intervals(days,err-errors["tree"])])
                passed[name].append(bool(delta[1]>0 and values[0]<=1.25*errors["tree"].mean()))
    pd.DataFrame(results,columns=["horizon","family","metric","point","lo","hi"]).to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(byfit,columns=["horizon","family","fit","point","lo","hi"]).to_csv(HERE/"fits.csv",index=False)
    pd.DataFrame(perday,columns=["horizon","family","day","mae"]).to_csv(OUT/"daily.csv",index=False)
    verdict = {k:dict(h3=v[0],h6=v[1],passed=all(v)) for k,v in passed.items()}
    (HERE/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(verdict)


if __name__ == "__main__":
    run()
