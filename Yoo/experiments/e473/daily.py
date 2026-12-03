"""Choose one guarded schedule per date from exogenous measurements available at decision time."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e468"))
from encode import base

PROJECT = "e473_daily_inflow_policy"
WIDTH = {"clock": 1, "inflow": 3, "change": 5}


def readings(record, step):
    assert step >= 2
    exo = record["exo"]
    pair = (exo[[step-2, step]][:, [0, 4]] / [1000., 50.]).astype(np.float32).astype(float)
    return np.r_[step, pair[1], pair[1]-pair[0]]


class DayRule:
    def __init__(self, records, width, fit, reader=None):
        self.records = records
        self.width = width
        self.fit = fit
        self.reader = reader
        self.prob = None

    def predict(self, x):
        step = int(x[0, 0])
        vector = readings(self.records, step)
        np.testing.assert_array_equal(vector[1:3], x[0, 1:])
        if self.reader is not None:
            vector = self.reader(step)
        p = np.zeros(len(base.direct.IDS))
        if self.fit is None:
            p[0] = 1
        else:
            center, scale, coef = self.fit
            feature = (vector[:self.width]-center)/scale
            p = softmax(np.r_[1., feature] @ coef)
        if self.prob is not None:
            np.testing.assert_array_equal(p, self.prob)
        self.prob = p
        return np.array([base.direct.IDS[p.argmax()]])


class DailyPolicy(base.Policy):
    def __init__(self, study, smoke):
        super().__init__(smoke)
        self.study = study

    def reader(self, day):
        return None

    def build(self, case):
        b = base.build(case)
        b.daily = np.zeros((len(case.day), 5))
        for day in np.unique(case.day[case.code > 0]):
            group = case.day == day
            code, = np.unique(case.code[group])
            step = int(14+6*((code-1)//3))
            vector = readings(self.study.days[str(day)], step)
            np.testing.assert_array_equal(case.sensors[0, group][:, [5, 9]], np.tile(vector[1:3], (group.sum(), 1)))
            reader = self.reader(day)
            b.daily[group] = vector if reader is None else reader(step)
        return b

    def training_features(self, banks, keep, method):
        matrices = [b.daily[k, :WIDTH[method]] for b, k in zip(banks, keep)]
        np.testing.assert_array_equal(*matrices)
        return matrices

    def live(self, study, case, stage, world, dyn, banks, method, selector):
        dates = case.day.astype("datetime64[D]")
        days = np.unique(dates)
        banned = np.unique(np.r_[days-1, days, days+1])
        models = {}
        history = banks[0].history
        for day in days:
            keep = np.flatnonzero((history.day+1 < day) & ~np.isin(history.day, banned))
            mature = np.unique(history.day[keep[history.active[keep]]])
            fit = self.fit(banks, [keep, keep], method) if len(mature) >= 2 else None
            models[day] = {method: DayRule(study.days[str(day)], WIDTH[method], fit, self.reader(day))}

        def measured(t, obs, x):
            return np.column_stack((np.full(len(obs), t), obs[:, 5], obs[:, 9]))

        ids, trace = base.direct.live(study, case, stage, world, models, method, measured)
        prob = np.zeros((len(dates), len(base.direct.IDS)))
        prob[:, 0] = 1
        for day in days:
            rows = dates == day
            chosen, = np.unique(ids[rows])
            p = models[day][method].prob
            if p is not None:
                prob[rows] = p
            assert chosen == base.direct.IDS[prob[rows][0].argmax()]
        if not self.smoke:
            base.planner.prior.pi.publish(study.out/f"{stage}_{world}_{method}_probs.npz",
                                          day=case.day, member=case.member, masks=base.direct.IDS, prob=prob)
        return ids, trace, None, []


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.seed is None:
        base.report(a.root, PROJECT, HERE, tuple(WIDTH))
    else:
        study = base.planner.prior.pi.HistoricalStudy(a.seed, a.root / PROJECT)
        policy = DailyPolicy(study, a.smoke)
        base.shrink.run(a.root, a.seed, a.smoke, build=policy.build, project_name=PROJECT, methods=tuple(WIDTH),
                        audit_baseline=True, live=policy.live, study=study)
