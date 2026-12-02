"""Verify date-excluded fits with augmented least squares and score the realized terminal states."""
import numpy as np
import pandas as pd

from profile_results import save_complete


def independent_tail(train_x, train_y, test_x):
    """Solve for each slot directly by SVD and predict individual members before averaging."""
    out = np.empty(test_x.shape[:-1], dtype=float)
    for slot in range(7):
        design = train_x[:, :, slot].reshape(-1, train_x.shape[-1])
        target = train_y[:, :, slot].ravel()
        count, width = design.shape
        scale = np.linalg.norm(design, axis=0) / np.sqrt(count)
        scale[scale == 0] = 1
        augmented = np.vstack((design / scale, np.sqrt(.01*count)*np.eye(width)))
        values = np.r_[target, np.zeros(width)]
        weights = np.linalg.lstsq(augmented, values, rcond=None)[0]
        out[:,slot] = (test_x[:,slot] / scale) @ weights
    return out


def date_errors(study, world, day, method, change, truth):
    assert change.shape == truth.shape == (5,21)
    return [dict(seed=study.seed,world=world,day=day,code=code,method=method,
                 measured_m3=observed,predicted_m3=value)
            for code,(observed,value) in enumerate(zip(truth.mean(axis=0),change.mean(axis=0)),1)]


def summarize(rows, method_count):
    frame = pd.DataFrame(rows)
    assert len(frame)==12*21*method_count and not frame.duplicated(["day","code","method"]).any()
    assert np.isfinite(frame[["measured_m3","predicted_m3"]]).all().all()
    delta = frame.predicted_m3-frame.measured_m3
    summary = (frame.assign(error=delta,absolute=delta.abs()).groupby(["seed","world","method"])
               .agg(dates=("day","nunique"),candidates=("error","size"),
                    mean_error_m3=("error","mean"),mae_m3=("absolute","mean")).reset_index())
    assert (summary.dates==12).all() and (summary.candidates==252).all()
    return frame,summary


def evaluate_omitted(study, world, days, x, y, predict, learned):
    rows = []
    for day in study.dates["fit"]:
        idx = list(days).index(day)
        # Remove the calendar date as a unit, including all schedules and all members.
        other = [i for i,d in enumerate(days) if d != day]
        assert len(other)==83 and len(set(other))==83
        with np.load(study.out/"models"/world/f"{day}.npz") as model:
            np.testing.assert_array_equal(model["days"], days[other])
            with np.load(study.out/"history"/world/f"{day}.npz") as held:
                np.testing.assert_array_equal(held["tail"],y[idx])
                predicted = predict(study.agent,held["terminal"],np.zeros_like(y[idx]),model)
        measured = y[idx].reshape(5,21)
        for method, values in predicted.items():
            np.testing.assert_array_equal(values[:,0],0.)
            change = values[:,1:]
            if method in learned:
                d = learned[method]
                independent = independent_tail(x[other,...,:d],y[other],x[idx,...,:d])
                np.testing.assert_allclose(change,independent.reshape(5,21),rtol=1e-10,atol=1e-7)
            if method == "during_only":
                np.testing.assert_array_equal(change,0.)
            rows.extend(date_errors(study,world,day,method,change,measured))
    frame,summary = summarize(rows,4)
    control_path = study.out/f"fixed_error_{world}.csv"
    if control_path.exists():
        controls = summary.loc[summary.method.isin(["frozen_reward","during_only"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(controls,pd.read_csv(control_path),rtol=1e-12,atol=1e-10)
    save_complete(frame,study.out/f"observed_terminal_{world}.csv")
    save_complete(summary,study.out/f"observed_error_{world}.csv")
    return summary
