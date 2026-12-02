"""Numerical checks for ridge, the physical saving sign and terminal readout on a real replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from branches import HistoricalStudy, PROJECT, WORLDS
from profile_results import save_complete
from terminal_value import LEARNED, differences, fit_linear, forecasts, load_training
from value_errors import independent_tail


def ridge_probe():
    rng = np.random.default_rng(296)
    x = rng.normal(size=(5,7,3,6))
    x[...,4] = 3*x[...,0]
    x[...,5] = 0
    y = rng.normal(size=x.shape[:-1])
    weights = fit_linear(x,y)
    for slot in range(7):
        design = x[:,slot].reshape(-1,6)
        target = y[:,slot].ravel()
        rms = np.sqrt((design**2).mean(axis=0))
        rms[rms==0] = 1.
        z = np.vstack([design/rms, np.sqrt(.01*len(target))*np.eye(6)])
        b = np.r_[target,np.zeros(6)]
        beta = np.linalg.lstsq(z,b,rcond=None)[0]
        np.testing.assert_allclose(weights[slot],beta/rms,atol=1e-12,rtol=0)


def real_probe(study,world):
    day = study.dates["fit"][0]
    with np.load(study.out/"scenarios"/"fit"/world/f"{day}.npz") as f:
        states, during = f["terminal"],f["during"]
    x, frozen = differences(study.agent,states)
    weights = {name:np.ones((7,d)) for name,d in LEARNED.items()}
    result = forecasts(study.agent,states,during,weights)
    assert states.shape==(20,7,4,11) and x.shape==(20,7,3,75)
    for j in range(4):
        norm = study.agent._t(study.agent.obs_normalizer(states[:,:,j,:].reshape(-1,11)))
        vr = study.agent.values(norm)[0].detach().cpu().numpy().astype(float).reshape(20,7)
        if j==0:
            reference = vr
        else:
            np.testing.assert_array_equal(frozen[:,:,j-1],(vr-reference)*2250)
    neutral = np.repeat(states[:,:,:1],4,axis=2)
    zero = forecasts(study.agent,neutral,np.zeros_like(during),weights)
    for name in result:
        assert np.isfinite(result[name]).all() and result[name].shape==(20,22)
        np.testing.assert_array_equal(result[name][:,0],0)
        np.testing.assert_array_equal(zero[name],0)
    for name,d in LEARNED.items():
        expected = during + x[...,:d].sum(axis=-1)
        np.testing.assert_allclose(result[name][:,1:],expected.reshape(20,21),rtol=0,atol=1e-12)
    # Code 11 and the first archived date are the prespecified physical replay fixture.
    with np.load(study.out/"history"/world/f"{day}.npz") as history:
        short = history["during"][:,3,1]
        after = history["tail"][:,3,1]
    with np.load(study.out.parent.parent/"e292_calendar_coverage"/f"s{study.seed}"/"training"/world/f"{day}.npz") as archived:
        total = archived["outcomes"][:,11,0]
    np.testing.assert_allclose(short+after,total,atol=1e-9,rtol=0)
    return dict(seed=study.seed,world=world,day=day,paths=len(states),slots=states.shape[1],
                adjusted_profiles=3,checked_terminal_pairs=x.size//75,sensor_features=11,full_features=75,
                history_code=11,history_members=len(short),history_during_m3=short.mean(),
                history_after_m3=after.mean(),history_total_m3=total.mean())


def fitted_probe(study,world):
    # This small check compares solvers, without scoring or choosing an operating schedule.
    days = np.array(study.dates["fit"])
    x,y = load_training(study,world,days)
    train_x = x[1:].reshape(-1,7,3,75)
    train_y = y[1:].reshape(-1,7,3)
    with np.load(study.out/"history"/world/f"{days[0]}.npz") as hold:
        states = hold["terminal"]
    weights = {name:fit_linear(train_x[...,:d],train_y) for name,d in LEARNED.items()}
    output = forecasts(study.agent,states,np.zeros_like(y[0]),weights)
    rows = []
    for name,d in LEARNED.items():
        reference = independent_tail(x[1:,...,:d],y[1:],x[0,...,:d]).reshape(5,21)
        result = output[name][:,1:]
        np.testing.assert_allclose(result,reference,rtol=1e-10,atol=1e-7)
        rows.append(dict(seed=study.seed,world=world,method=name,numerical_fit_days=len(days)-1,
                         held_date=days[0],predictions=result.size,
                         max_solver_difference_m3=float(np.abs(result-reference).max())))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--fitted-probe",action="store_true")
    p.add_argument("--worlds",nargs="+",choices=WORLDS,default=WORLDS)
    a = p.parse_args()
    ridge_probe()
    study = HistoricalStudy(a.seed,a.root/PROJECT)
    if a.fitted_probe:
        table = pd.DataFrame([row for w in a.worlds for row in fitted_probe(study,w)])
        print(table.to_string(index=False))
        if tuple(a.worlds)==tuple(WORLDS):
            save_complete(table,study.out/"fitted_readout_verification.csv")
        raise SystemExit
    rows = [real_probe(study,w) for w in a.worlds]
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    if tuple(a.worlds)==tuple(WORLDS):
        save_complete(out,study.out/"readout_verification.csv")
