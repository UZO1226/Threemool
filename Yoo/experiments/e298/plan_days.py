"""Commit all five morning-only controllers before measuring a target day's outcomes."""
from pathlib import Path
import sys

import numpy as np

from day_weights import choose, fit_splits, forest_weights

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e293"))
from scenario_inputs import nearest_dates


TREES = {"decision_fcsrl":"decision", "prediction_fcsrl":"prediction", "decision_sensor":"decision"}
METHODS = (*TREES, "uniform_history", "nearest_sensor")


def plans(training, features, dates, query, stage):
    past = training["day"]
    cost, volume = training["cost"], training["volume"]
    assert features.shape == (84,12) and query.shape == (len(dates),12)
    assert np.isfinite(query).all() and np.isfinite(features).all() and np.isfinite(cost).all()
    assert (np.diff(past.astype("datetime64[D]")) == np.timedelta64(1,"D")).all()
    np.testing.assert_array_equal(features[:,:11],training["obs"])
    np.testing.assert_array_equal(cost[:,:,0],0.)
    assert np.isfinite(volume).all() and (volume>0).all()
    weeks = np.arange(len(past))//7
    if stage == "fit":
        np.testing.assert_array_equal(dates,past[::7])
        np.testing.assert_array_equal(query,features[::7])
        folds = weeks[::7]
    else:
        assert (dates>past[-1]).all()
        folds = np.full(len(dates),-1)
    result = dict(day=dates,opening=query[:,:11],feasibility=query[:,11],training_days=past)
    for method in METHODS:
        weights = np.zeros((len(dates),len(past)))
        codes = np.zeros(len(dates),dtype=int)
        split_counts = np.zeros((len(dates),2),int)
        for excluded in np.unique(folds):
            selected = np.flatnonzero(folds==excluded)
            eligible = np.flatnonzero(weeks!=excluded)
            if method in TREES:
                width = 11 if method=="decision_sensor" else 12
                trees = fit_splits(features[:,:width],cost,volume,weeks,TREES[method],
                                   omitted_week=None if excluded==-1 else excluded)
                weights[selected] = forest_weights(trees,query[selected,:width],len(past))
                split_counts[selected] = [sum(t.column>=0 for t in trees),sum(t.column==11 for t in trees)]
            elif method=="uniform_history":
                weights[np.ix_(selected,eligible)] = 1/len(eligible)
            else:
                sensor = features[eligible,:11]
                sd = sensor.std(axis=0)
                sd[np.ptp(sensor,axis=0)==0] = 1.
                for i in selected:
                    near = nearest_dates(dates[i],query[i,:11],past[eligible],sensor,sd)
                    weights[i,np.searchsorted(past,near)] = .25
            if excluded!=-1:
                np.testing.assert_array_equal(weights[np.ix_(selected,weeks==excluded)],0.)
            codes[selected] = choose(weights[np.ix_(selected,eligible)],cost[:,eligible],volume[:,eligible])[0]
        result[method] = codes
        result[method+"_weights"] = weights
        if method in TREES:
            result[method+"_splits"] = split_counts
    return result
