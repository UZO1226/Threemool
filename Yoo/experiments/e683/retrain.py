"""Fit the 45, 60, and 75 minute decisions using completed paired response trajectories."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e682"))
from contexts import BOTH, CONTEXTS, prior, native, read
from e672.prices import learn, metrics
from e683.controller import Controller, fit_controller
from e683.endpoints import verify as verify_endpoints

KEY = prior.KEY
MODES = ("low_full","first_full","requested")


def neutral_days(root):
    groups, costs = [], []
    for seed in range(10,15):
        for world in ("raw","refit"):
            source = root/"e678_unique_prefix_donors"/f"s{seed}"/world
            for path in sorted(source.glob("batch_*.npz")):
                with np.load(path) as f:
                    rows = pd.DataFrame(dict(seed=seed,world=world,day=f["day"],
                                             member=f["member"],active=f["code"]>0))
                    baseline = np.stack([prior.physical(f["neutral"],end) for end in prior.nearby.ENDS],axis=1)
                groups.append(rows)
                costs.append(baseline)
    frame = pd.concat(groups,ignore_index=True)
    assert len(frame)==2250 and frame.day.nunique()==45 and frame.active.sum()==1720
    keys = ["seed","world","day","member"]
    assert not frame.duplicated(keys).any()
    assert (frame.groupby(keys[:-1]).size()==5).all()
    recorded = pd.read_csv(HERE.parent/"e677/calendar.csv").set_index(["seed","day"]).code
    expected = recorded.loc[pd.MultiIndex.from_frame(frame[["seed","day"]])].to_numpy()>0
    np.testing.assert_array_equal(frame.active,expected)
    return frame,np.concatenate(costs)


def augment(bank,x,donor,extra,base):
    idx = np.flatnonzero(extra.active)
    cols = ["seed","world","day","member"]
    pos = donor.frame.set_index(cols).index.get_indexer(pd.MultiIndex.from_frame(extra.iloc[idx][cols]))
    np.testing.assert_array_equal(np.sort(pos),np.arange(len(donor.frame)))
    features = np.zeros((len(extra),*x.shape[1:]),dtype=x.dtype)
    features[idx] = donor.features[pos]
    delta = np.zeros((len(extra),*bank.delta.shape[1:]),dtype=bank.delta.dtype)
    delta[idx] = donor.delta[pos]
    joined = SimpleNamespace(frame=pd.concat((bank.frame[KEY+["active"]],extra.assign(stage="aux")),ignore_index=True),
                             base=np.concatenate((bank.base,base)),delta=np.concatenate((bank.delta,delta)))
    return joined,np.concatenate((x,features))


def weekly(bank,x,cuts,calendar,only_rows=None):
    logs,training,controllers = [],[],{}
    dates = pd.to_datetime(bank.frame.day)
    for cut,rows in calendar.groupby(cuts).indices.items():
        if only_rows is not None:
            rows = np.intersect1d(rows,only_rows)
            if not len(rows):
                continue
        before = dates+pd.Timedelta(days=1)<pd.Timestamp(cut)
        past = np.flatnonzero(before & bank.frame.stage.isin(("fit","aux")))
        # Only fully observed past data enter fitting and constraint-price selection.
        history = SimpleNamespace(frame=bank.frame.iloc[past].reset_index(drop=True),
                                  base=bank.base[past],delta=bank.delta[past])
        historical_x = x[past]
        fitted,steps,archive = learn(history,historical_x,np.arange(len(past)),np.empty(0,int))
        selected = [s for s in steps if s["mode"]=="pool" and s.get("chosen",False)]
        assert len(selected)==int(bank.frame.iloc[past].query("active").day.nunique()>=2)
        step = selected[0]["step"] if selected else -1
        price = archive["pool_prices"][step] if selected else None
        model = fit_controller(history,historical_x,price)
        historic = model.follow(len(past),lambda r,b,k: historical_x[r,b,:k])
        np.testing.assert_array_equal(historic,fitted["pool"])
        controllers[cut] = model
        arms = model.follow(len(rows),lambda r,b,k: x[rows[r],b,:k])
        logs.append(calendar.iloc[rows][KEY+["active"]].assign(row=rows,cutoff=cut,arm=arms,step=step))
        training.extend(dict(cutoff=cut,**s) for s in steps if s["mode"]=="pool")
    return pd.concat(logs).sort_values("row"),training,controllers


def check_and_save(programs,log,x,path):
    arrays = {k:data for prefix,model in programs.items() for k,data in model.arrays(prefix).items()}
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory)/path.name
        np.savez_compressed(temp,**arrays)
        with np.load(temp) as archive:
            for (cut,ctx),g in log.groupby(["cutoff","training_context"]):
                prefix = f"{'native' if ctx<0 else ctx}_{cut}"
                model = Controller.restore(archive,prefix)
                r = g.row.to_numpy()
                np.testing.assert_array_equal(model.follow(len(r),lambda i,b,k: x[r[i],b,:k]),g.arm)
        temp.replace(path)
    (HERE/(path.stem+".sha256")).write_text(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n")


def score(bank,log):
    table = metrics(bank,log.assign(branch=log.arm//2))
    seeds = table.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
    seeds["both"] = seeds.fit & seeds.check
    return table,seeds.reset_index()


def run(root,native_only,pilot):
    bank,cuts,_ = prior.nearby.load(root)
    x,context = native(root,bank)
    calendar = bank.frame
    selected = np.flatnonzero((cuts=="2021-07-26") & (calendar.seed==11)) if pilot else None
    original,training,models = weekly(bank,x,cuts,calendar)
    archive = pd.read_csv(HERE.parent/"e672/decisions.csv").query("mode=='pool'").set_index(KEY)
    np.testing.assert_array_equal(original.arm,archive.loc[pd.MultiIndex.from_frame(original[KEY]),"arm"])
    steps = pd.DataFrame(training)
    stored_steps = pd.read_csv(HERE.parent/"e672/training.csv").query("mode=='pool'")
    for k in ("step","cutoff","violation","worst_air"):
        left,right = steps[k].to_numpy(),stored_steps[k].to_numpy()
        if k in ("violation","worst_air"):
            np.testing.assert_allclose(left,right,atol=1e-8,rtol=0)
        else:
            np.testing.assert_array_equal(left,right)
    original = original.assign(mode="native",training_context=-1,live_context=context)
    table,_ = score(bank,original)
    keys = prior.nearby.policy.KEY+["control","end"]
    ref = pd.read_csv(HERE.parent/"e672/metrics.csv").query("mode=='pool'").set_index(keys)
    test = table.set_index(keys).loc[ref.index]
    for k in [*prior.nearby.FIELDS,"saving","half"]:
        np.testing.assert_allclose(test[k],ref[k],atol=1e-8,rtol=0)
    logs = [original]
    records = [dict(context="native",**row) for row in training]
    print(len(original),"native evaluations and",len(ref),"physical endpoints matched",flush=True)
    programs = {f"native_{cut}":model for cut,model in models.items()}
    destination = root/"e683_retrained_controllers"
    destination.mkdir(exist_ok=True)
    if native_only:
        verify_endpoints(root,original,table).to_csv(HERE/"native_six_conditions.csv",index=False)
        check_and_save(programs,original,x,destination/"native_controllers.npz")
        return
    donors = read(root)
    extra,base = neutral_days(root)
    delta_days = np.abs(np.subtract.outer(np.unique(extra.day).astype("datetime64[D]"),
                                           np.unique(calendar.day).astype("datetime64[D]")))
    assert delta_days.min() > np.timedelta64(1,"D")
    routes = np.stack([np.full(len(context),BOTH),3*(context//3)+BOTH,context])
    for c,donor in enumerate(donors):
        use = routes==c
        if pilot:
            mask = np.zeros(len(context),bool)
            mask[selected] = True
            use &= mask
        if not use.any():
            continue
        joined,all_x = augment(bank,x,donor,extra,base)
        full,training,models = weekly(joined,all_x,cuts,calendar,selected)
        programs.update({f"{c}_{cut}":model for cut,model in models.items()})
        records.extend(dict(context=c,**s) for s in training)
        for mode,keep in zip(MODES,use):
            matched = full.loc[keep[full.row.to_numpy()]]
            logs.append(matched.assign(mode=mode,training_context=c,live_context=context[matched.row]))
        print(CONTEXTS[c],int(use.sum()),"evaluation assignments",flush=True)
    log = pd.concat(logs)
    if pilot:
        log = log[log.row.isin(selected)]
        assert log.groupby("mode").size().eq(len(selected)).all()
        print(metrics(bank,log.assign(branch=log.arm//2)).query("control=='policy'")[["mode","world","end","saving","half"]].to_string(index=False))
        return
    assert not log.duplicated(["mode","row"]).any() and len(log)==4*len(calendar)
    table,seeds = score(bank,log)
    print(seeds.groupby(["mode","control"])[["fit","check","both"]].sum().to_string())
    verify_endpoints(root,log,table).to_csv(HERE/"six_conditions.csv",index=False)
    check_and_save(programs,log,x,destination/"controllers.npz")
    for name,frame in (("decisions",log),("training",pd.DataFrame(records)),("metrics",table),("by_seed",seeds)):
        frame.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--native-only",action="store_true")
    group.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.native_only,args.pilot)
