"""Independently apply the three fitted rules to plant routes and original sensor histories."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e616 import verify as prior
from e623.verify import costs


def reading(path, stop):
    last = path[stop-1]
    change = last[1:].astype(np.float32).astype(float)-path[stop-2,1:].astype(np.float32).astype(float)
    return dict(volume=.25*last[0], change_nh=change[0], change_do=change[1])


def decide(rule, sensors):
    return rule.above if rule.field=="constant" else (sensors[rule.field]>rule.threshold)==rule.above


def run(root):
    keys, ids = prior.KEY, prior.ID
    decisions = pd.read_csv(HERE/"decisions.csv")
    rules = pd.read_csv(HERE/"rules.csv",dtype={"stage":str},float_precision="round_trip",keep_default_na=False)
    controls = {(r.cutoff,r.stage): r for r in rules.itertuples()}
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(keys+["method","end"])
    sources = pd.read_csv(prior.part.late.HERE/"decisions.csv").query("method=='after'").groupby(keys)
    menus = pd.read_csv(HERE.parent/"e616/decisions.csv").query("method=='table'").groupby(keys)
    old = pd.read_csv(HERE.parent/"e626/decisions.csv").groupby(keys)
    fit_dates = set(decisions.query("stage=='fit'").day)
    first_check = decisions.query("stage=='check'").day.min()
    historical = []
    count = 0
    for key,g in decisions.groupby(keys):
        (day,member,routes,paths,off),code,_ = prior.scalar_case(root,*key)
        rr = np.arange(len(day))
        ix = pd.MultiIndex.from_arrays([day,member],names=ids)
        saved = g.set_index(ids).loc[ix]
        ranked = menus.get_group(key).set_index(ids).reindex(ix)[prior.AC].fillna(0).to_numpy(int)
        arms = old.get_group(key).set_index(ids).loc[ix]
        program = sources.get_group(key).set_index(ids).reindex(ix).program.fillna(0).to_numpy(int)
        options = routes[27+prior.part.late.options(program),rr[:,None]]
        trace = paths[options[rr[:,None],ranked],rr[:,None]]
        for r,entry in enumerate(saved.itertuples()):
            date = pd.Timestamp(str(day[r]) if key[1]=="fit" else first_check)
            cutoff = str((date-pd.Timedelta(days=date.weekday())).date())
            assert cutoff==entry.cutoff
            count += 1
            if not code[r]:
                assert entry.prefix==0 and not entry.eligible and entry.joint==entry.keep==entry.early==0
                continue
            t = 15 + 6*((code[r]-1)//3)
            candidates = trace[r]
            if key[1]=="fit":
                for j in range(3):
                    step = t+j
                    prefixes = {}
                    for a,path in enumerate(candidates):
                        prefixes.setdefault(tuple(path[t:step,0]),[]).append(a)
                    for same in prefixes.values():
                        if len(set(candidates[same,step,0]))>1:
                            historical.append((day[r],j,reading(candidates[same[0]],step)))
            first = [list(ranked[r]).index(arms.iloc[r][name]) for name in ("low_id","high_id")]
            high = (candidates[first[0],t,0]!=candidates[first[1],t,0] and
                    decide(controls[cutoff,"45"],reading(candidates[0],t)))
            current = first[int(high)]
            prefix = int(high)
            for step, minute in ((t+1,"60"),(t+2,"75")):
                opposite = [a for a,path in enumerate(candidates)
                            if np.array_equal(path[:step],candidates[current,:step])
                            and path[step,0]!=candidates[current,step,0]]
                alternate = opposite[0] if opposite else current
                obs = reading(candidates[current],step)
                flip = bool(opposite) and decide(controls[cutoff,minute],obs)
                if minute=="60":
                    prefix = 2*prefix+int(flip)
                    current = alternate if flip else current
                    past = obs
                else:
                    assert prefix==entry.prefix and entry.keep==current and bool(opposite)==entry.eligible
                    assert alternate==entry.alternative and entry.joint==(alternate if flip else current)
                    assert entry.early==(alternate if decide(controls[cutoff,"early75"],past) else current)
        for end in (95,120):
            base = costs(off,end).mean(axis=0)
            sums = {m:costs(trace[rr,saved[m]],end).sum(axis=0) for m in ("joint","keep","early")}
            sums["matched"] = sums["keep"].copy()
            for _,rows in saved.reset_index().groupby(["day","prefix"]).indices.items():
                eligible = rows[saved.eligible.to_numpy()[rows]]
                if len(eligible):
                    p = np.mean(saved.joint.to_numpy()[eligible]!=saved.keep.to_numpy()[eligible])
                    for idx in eligible:
                        alt = int(saved.alternative.iloc[idx])
                        keep = int(saved.keep.iloc[idx])
                        sums["matched"] += p*(costs(trace[idx,[alt]],end)-costs(trace[idx,[keep]],end))[0]
            for method,total in sums.items():
                delta = total/len(rr)-base
                saving = -100*delta[0]/base[0]
                result = metrics.loc[(*key,method,end)]
                np.testing.assert_allclose(np.r_[delta,saving],result[[*prior.COLS,"saving"]].to_numpy(float),atol=1e-8,rtol=0)
                assert result.half == (saving>=.5-1e-9 and (delta[1:]<=[1e-9,1e-9,.05+1e-9]).all())
    for rule in rules.itertuples():
        days = {d for d in fit_dates if pd.Timestamp(d)+pd.Timedelta(days=1)<pd.Timestamp(rule.cutoff)}
        assert rule.training_days == "|".join(sorted(days))
        if rule.field!="constant":
            j = {"45":0,"60":1,"75":2,"early75":1}[rule.stage]
            values = [obs[rule.field] for day,stage,obs in historical if day in days and stage==j]
            np.testing.assert_allclose(np.median(values),rule.threshold,rtol=0,atol=1e-9)
    assert count==1200 and len(metrics)==160
    print(f"Verified {count} sequential decisions, {len(rules)} rules and {len(metrics)} physical endpoints")


if __name__=="__main__":
    run(Path(sys.argv[1]))
