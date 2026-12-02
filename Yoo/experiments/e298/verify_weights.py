"""Numerical checks on synthetic costs and outcome-free inputs from frozen FCSRL agents."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from day_weights import choose, eligible_splits, fit_splits, forest_weights, morning_features, partition, week_samples
from plan_days import METHODS, plans
from prescribe import park
from scenario_inputs import opening_observation


def probe():
    x = np.tile([[0,0],[0,1],[1,0],[1,1]],(21,1))
    n = len(x)
    weeks = np.repeat(np.arange(12),7)
    data = np.zeros((2,n,22,4))
    volume = np.full((2,n),100.)
    data[:,:,1,0] = np.where(x[:,0]==0,2.,-2.)
    data[:,:,2,0] = -data[:,:,1,0]
    data[:,:,3:,0] = -5.
    data[:,:,3:,1:] = (3 + x[:,1,None,None])
    first, second = np.arange(28), np.arange(28,56)
    for crit, column in (("decision",0),("prediction",1)):
        tree = partition(x, first, second, data[:,first], volume[:,first],crit)
        assert tree.column==column
        assert all(np.isin(tree.leaf(row),second).all() for row in x)
        np.testing.assert_array_equal(tree.left,np.flatnonzero(x[second,column]==0)+second[0])
    trees = fit_splits(x,data,volume,weeks,"decision",omitted_week=3)
    assert len(trees)==11
    queries = np.array([[0,0],[1,1],[0,0]])
    weights = forest_weights(trees,queries,n)
    np.testing.assert_array_equal(weights[:,weeks==3],0.)
    np.testing.assert_array_equal(weights[0],weights[2])
    codes,gain = choose(weights,data,volume)
    np.testing.assert_array_equal(codes,[1,2,1])
    np.testing.assert_allclose(gain,2.,rtol=0,atol=1e-12)
    # Deliberately destroy the excluded week's outcomes, including its neutral values.
    changed = data.copy()
    changed[:,weeks==3] = 99.
    altered = fit_splits(x,changed,volume,weeks,"decision",omitted_week=3)
    np.testing.assert_array_equal(forest_weights(altered,queries,n),weights)
    np.testing.assert_array_equal(choose(weights,changed,volume)[0],codes)
    water_failure = data.copy()
    water_failure[1,:,1:3,1] = 3.
    np.testing.assert_array_equal(choose(weights,water_failure,volume)[0],0)
    constant = np.zeros_like(x)
    roots = fit_splits(constant,data,volume,weeks,"decision")
    assert all(t.column==-1 for t in roots)
    np.testing.assert_allclose(forest_weights(roots,queries,n),1/n,rtol=0,atol=1e-12)

    features = np.zeros((n,12))
    features[:,0] = x[:,1]
    features[:,11] = x[:,0]
    dates = (np.datetime64("2021-01-01")+np.arange(n)).astype(str)
    training = dict(day=dates,obs=features[:,:11],cost=data,volume=volume)
    fitted = plans(training,features,dates[::7],features[::7],"fit")
    expected = np.where(features[::7,11]==0,1,2)
    np.testing.assert_array_equal(fitted["decision_fcsrl"],expected)
    assert (fitted["decision_fcsrl_splits"][:,1]==11).all()
    for method in METHODS:
        weights = fitted[method+"_weights"]
        for i,week in enumerate(weeks[::7]):
            np.testing.assert_array_equal(weights[i,weeks==week],0.)
    redundant = features.copy()
    redundant[:,11] = redundant[:,0]
    assert split_geometry(redundant,weeks,None)["new_to_sensors"]==0
    assert split_geometry(features,weeks,None)["rotations_with_new"]==12
    next_days = (np.datetime64("2021-08-01")+np.arange(3)).astype(str)
    future = plans(training,features,next_days,features[:3],"check")
    single = plans(training,features,next_days[1:2],features[1:2],"check")
    for method in METHODS:
        np.testing.assert_array_equal(future[method][1:2],single[method])
        np.testing.assert_array_equal(future[method+"_weights"][1],single[method+"_weights"][0])
    np.testing.assert_array_equal(future["decision_fcsrl"],[1,1,2])
    np.testing.assert_array_equal(future["uniform_history"],0)
    assert (future["nearest_sensor_weights"]>0).sum(axis=1).tolist()==[4,4,4]


def split_geometry(features, weeks, omitted):
    available = new = rotations = rotations_with_new = 0
    for structure,estimation in week_samples(weeks,omitted):
        sensor,score = set(),set()
        for col,_,left,_ in eligible_splits(features,structure,estimation):
            # Keep the side excluding the first structure day, so reversing children is equivalent.
            key = np.packbits(left != left[0]).tobytes()
            (score if col==11 else sensor).add(key)
        extra = score - sensor
        available += len(score)
        new += len(extra)
        rotations += 1
        rotations_with_new += bool(extra)
    return dict(rotations=rotations,rotations_with_new=rotations_with_new,
                score_partitions=available,new_to_sensors=new)


def verify_inputs(root, geometry_path=None):
    prep = root/"e139/main/prefix108/prepared"
    park.choices.base.DeviceConfig().select_device(-1)
    torch.set_num_threads(1)
    _, records = park.choices.folds.load_days(prep/"data.pkl")
    rows, geometry = [], []
    for seed in range(10,15):
        # The public archive's obs/day members are the only fields read in this check.
        with np.load(root/"e292_calendar_coverage"/f"s{seed}"/"model_all_84.npz") as model:
            x = model["obs"]
            dates = model["day"].astype("datetime64[D]")
        assert x.shape == (84,11) and (np.diff(dates)==np.timedelta64(1,"D")).all()
        runtime_inputs = np.stack([opening_observation(records[str(d)]) for d in dates])
        np.testing.assert_array_equal(x,runtime_inputs)
        agent = park.choices.trial.factory("fcsrl",seed,prep,park.choices.base.common.config(66))
        agent.load(root/"e139/main/prefix108/fcsrl"/f"seed_{seed}"/"model_final")
        before = agent.obs_normalizer.state()
        measured = morning_features(agent,x)
        np.testing.assert_array_equal(measured[:,:11],x)
        with torch.no_grad():
            state = agent._t(agent.obs_normalizer(x))
            logits = agent.feasi_head(agent.fixed_encoder.zs(state)).detach().cpu().numpy().astype(float)
        prob = np.exp(logits-logits.max(axis=1,keepdims=True))
        mean = (prob/prob.sum(axis=1,keepdims=True)) @ np.linspace(agent.bucket_low,agent.bucket_high,agent.n_buckets)
        decoded = np.sign(mean)*np.expm1(np.abs(mean))
        np.testing.assert_allclose(measured[:,-1],decoded,rtol=1e-5,atol=1e-6)
        singles = np.array([morning_features(agent,row[None])[0,-1] for row in x])
        np.testing.assert_array_equal(measured[:,-1],singles)
        batch = agent.next_feasibility(agent.obs_normalizer(x))
        np.testing.assert_allclose(measured[:,-1],batch,rtol=1e-5,atol=1e-6)
        assert before==agent.obs_normalizer.state()
        weeks = np.arange(len(x))//7
        for omitted in [None,*range(12)]:
            geometry.append(dict(seed=seed,omitted_week=-1 if omitted is None else omitted,
                                 **split_geometry(measured,weeks,omitted)))
        rows.append(dict(seed=seed,days=len(x),distinct_scores=len(np.unique(measured[:,-1])),
                         min_score=measured[:,-1].min(),max_score=measured[:,-1].max(),
                         max_decode_error=np.abs(decoded-measured[:,-1]).max(),
                         max_batch_error=np.abs(batch-measured[:,-1]).max()))
    if geometry_path is not None:
        pd.DataFrame(geometry).to_csv(geometry_path,index=False)
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--geometry",type=Path)
    a=p.parse_args()
    probe()
    print("synthetic decision split, prediction split, omitted week, and fallback verified",flush=True)
    if a.root:
        table=verify_inputs(a.root,a.geometry)
        if a.output:
            table.to_csv(a.output,index=False)
        print(table.to_string(index=False))
