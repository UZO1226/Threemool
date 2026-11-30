"""Audit e164, then count prospective opportunities without simulating or scoring e165."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import nct, t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e164'))
import pilot


def main():
    fit, cal, ev = pilot.load(pilot.RAW)
    x = lambda d: d['x'][d['normal']][:, [0, -2]]
    y = lambda d: d['target'][d['normal']]
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    lr.fit(x(fit), y(fit))
    c, e = [lr.decision_function(x(d)) for d in (cal, ev)]
    scores = pd.read_csv(pilot.OUT/'eval_scores.csv', float_precision='round_trip')
    np.testing.assert_array_equal(scores.event, y(ev))
    scores['lr_two'] = e
    saved = pd.read_csv(pilot.OUT/'results.csv',float_precision='round_trip')
    for method in ('trend', 'mlp', 'random', 'supervised_encoder', 'real_repr', 'lr_two'):
        a = scores[method].to_numpy()
        th = (pilot.cutoff(c, y(cal)) if method=='lr_two'
              else saved.query("method==@method and mode=='frozen'").threshold.item())
        print(method, 'AP',round(average_precision_score(y(ev), a),4),
              'frozen TP/FP', ((a>th)&y(ev)).sum(), ((a>th)&~y(ev)).sum(),
              'matched TP',((a>pilot.cutoff(a,y(ev))) & y(ev)).sum())
    prep = Path('/home/jio/fcsrl_src/results/e139/main/prefix148/prepared/data.pkl')
    data = pd.read_pickle(prep)['data']
    for period in (('2021-08-22','2021-09-30'),('2021-10-01','2021-11-09')):
        all_events, positive, n = set(), 0, 0
        for date, day in data.loc[slice(*period)].groupby(lambda idx: idx.date()):
            nh = day.nh4.to_numpy()
            for i in range(4, len(nh)-4):
                if nh[i]>4:
                    continue
                n += 1
                future = nh[i+1:i+5] > 4
                if future.any():
                    positive += 1
                    all_events.add((date,i+1+future.argmax()))
        print(period,n,positive,len(all_events),len({d for d,_ in all_events}))
    for n in (40,8):
        crit=t.ppf(.975,n-1)
        def power(d):
            nc=np.sqrt(n)*d
            return 1 - nct.cdf(crit, n-1, nc) + (1 - nct.cdf(crit, n-1, -nc))
        print('80% planning MDE in independent paired-unit SDs',n,brentq(lambda d:power(d)-.8,.01,1.5))
if __name__=='__main__':
    main()
