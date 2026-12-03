"""Count day-to-overnight air reversals in paired process models with identical follow-up commands."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = "e681_both_first_supplies"


def differences(path):
    with np.load(path) as data:
        day,member,code,air = data["day"],data["member"],data["code"],data["paths"][...,0]
    rows = []
    for date in np.unique(day):
        subset = day==date
        np.testing.assert_array_equal(member[subset],np.arange(5))
        assert len(np.unique(code[subset]))==1
        # Integrate the paired high-minus-low flow before averaging across members.
        flow = (air[12:,subset]-air[:12,subset]).mean(axis=1)/4
        by_end = np.column_stack((flow[:,:95].sum(axis=1),flow.sum(axis=1)))
        for a,(today,overnight) in enumerate(by_end):
            rows.append(dict(day=date,continuation=a,today=today,overnight=overnight))
    return day,member,code,rows


def signs(x):
    return np.where(np.abs(x)<=1e-7,0,np.sign(x)).astype(int)


def count(root,partial):
    tables = []
    receipts = []
    for seed in range(10,15):
        folder = root/PROJECT/f"s{seed}"
        common = sorted(set(f.name for f in (folder/"raw").glob("batch_*.npz")) &
                        set(f.name for f in (folder/"refit").glob("batch_*.npz")))
        if not partial:
            assert common==[f"batch_{n}.npz" for n in range(6)]
        for name in common:
            pairs = [differences(folder/w/name) for w in ("raw","refit")]
            for a,b in zip(pairs[0][:3],pairs[1][:3]):
                np.testing.assert_array_equal(a,b)
            receipts.append((seed,name))
            if not len(pairs[0][0]):
                continue
            raw,refit = [pd.DataFrame(p[-1]).set_index(["day","continuation"]) for p in pairs]
            pd.testing.assert_index_equal(raw.index,refit.index)
            table = raw.add_prefix("raw_").join(refit.add_prefix("refit_")).reset_index()
            tables.append(table.assign(seed=seed,batch=name))
    if not tables:
        print("No complete matched active dates yet")
        return
    data = pd.concat(tables,ignore_index=True)
    key = ["seed","day","continuation"]
    assert not data.duplicated(key).any()
    assert data.groupby(["seed","day"]).size().eq(12).all()
    for world in ("raw","refit"):
        a,b = signs(data[f"{world}_today"]),signs(data[f"{world}_overnight"])
        data[world+"_less_then_more"] = (a==-1)&(b==1)
        data[world+"_more_then_less"] = (a==1)&(b==-1)
    for direction in ("less_then_more","more_then_less"):
        data["both_"+direction] = data["raw_"+direction]&data["refit_"+direction]
    data["both_reversed"] = ((data.raw_less_then_more|data.raw_more_then_less) &
                             (data.refit_less_then_more|data.refit_more_then_less))
    flags = ["raw_less_then_more","raw_more_then_less","refit_less_then_more","refit_more_then_less",
             "both_reversed","both_less_then_more","both_more_then_less"]
    if (11,"batch_2.npz") in receipts:
        pilot = data.query("seed==11 and batch=='batch_2.npz'").groupby("day")[flags].sum()
        old = pd.read_csv(HERE/"pilot.csv").set_index("day")
        np.testing.assert_array_equal(pilot,old.loc[pilot.index,flags])
    print(len(receipts),"matched batches,",data.day.nunique(),"distinct dates,",
          len(data[key[:2]].drop_duplicates()),"seed-date pairs,",len(data),"continuation comparisons")
    print(data[flags].sum().to_string(),flush=True)
    if partial:
        return
    by_model = pd.read_csv(HERE/"paired_effects.csv").set_index(key+["world"])
    ordered = pd.MultiIndex.from_frame(data[key])
    for world in ("raw","refit"):
        reported = by_model.xs(world,level="world").loc[ordered]
        np.testing.assert_allclose(data[[world+"_today",world+"_overnight"]],reported[["air_95","air_120"]],
                                   atol=1e-7,rtol=0)
        np.testing.assert_array_equal(data[world+"_less_then_more"]|data[world+"_more_then_less"],
                                      reported.reversed)
    summary = data.groupby(["seed","day"])[flags].sum().reset_index()
    assert len(summary)==172 and summary.day.nunique()==43 and len(ordered)==2064
    summary.to_csv(HERE/"model_pairs_by_day.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--partial",action="store_true")
    args = p.parse_args()
    count(args.root,args.partial)
