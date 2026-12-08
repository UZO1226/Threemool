"""Rank next-interval changes on unique observed transitions."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path('/home/jio/fcsrl_src/results')
METHODS = ('M', 'A', 'P')
TIMES = np.arange(8, 92)
LEVEL = .1


def score_day(day, state, exo, flow, reg, upper):
    current = state[day, TIMES]
    previous = flow[day, TIMES-1]
    values = []
    for dose in (flow[day, TIMES], previous):
        x = np.column_stack((current, exo[day, TIMES], dose/1000, previous/1000))
        x[:,4] = 0.
        result = (current[:,4] + reg.predict(x)).clip(0, upper)
        values.append(result - current[:,4])
    values.append(current[:,4] - state[day, TIMES-1, 4])
    return np.stack(values, axis=1)


def weighted_ap(scores, truth, days, multiplicity):
    """Compute pooled AP for date bootstrap samples, including score ties."""
    order = np.argsort(-scores, kind='stable')
    end = np.r_[scores[order][1:] != scores[order][:-1], True]
    answer = []
    for start in range(0, len(multiplicity), 64):
        weights = multiplicity[start:start+64, days[order]]
        total = np.cumsum(weights, axis=1)[:,end]
        hits = np.cumsum(weights * truth[order], axis=1)[:,end]
        precision = hits / np.maximum(total, 1)
        increments = np.diff(hits, axis=1, prepend=0)
        answer.extend((precision * increments).sum(1) / np.maximum(hits[:,-1], 1))
    return np.array(answer)


def smoke():
    s = np.array([1.,1.,3.,-1.])
    y = np.array([True,False,True,False])
    days = np.array([0,1,1,2])
    w = np.array([[1,1,1],[0,0,2],[3,2,1]])
    for result, weights in zip(weighted_ap(s,y,days,w),w):
        idx = np.repeat(np.arange(len(y)),weights[days])
        expected = average_precision_score(y[idx],s[idx]) if y[idx].any() else 0.
        np.testing.assert_allclose(result,expected)


def analyze(frame, out):
    day_index = np.unique(frame.date,return_inverse=True)[1]
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ids = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    weights = np.zeros((len(ids)+1,27),dtype=int)
    weights[0] = 1
    for row, sample in zip(weights[1:], ids):
        row[:] = np.bincount(sample,minlength=27)
    intervals, metrics = [], []
    for kind, use in [('all',np.ones(len(frame),dtype=bool)),('onset',frame.P.abs().values<=LEVEL)]:
        sub = frame[use]
        truth = abs(sub.change.to_numpy())>LEVEL
        index = day_index[use]
        no_positive = (weights[1:,index[truth]].sum(1)==0).sum()
        aps = {}
        for name in METHODS:
            scores = abs(sub[name].to_numpy())
            aps[name] = weighted_ap(scores,truth,index,weights)
            alarm = scores > sub['threshold_'+name].values
            tp = (alarm & truth).sum()
            fp = (alarm & ~truth).sum()
            fn = (~alarm & truth).sum()
            metrics.append((kind,name,len(sub),truth.sum(),truth.mean(),aps[name][0],tp,fp,fn,
                            tp/(tp+fp) if tp+fp else np.nan,tp/(tp+fn) if tp+fn else np.nan,
                            no_positive))
        comparators = ('P','A') if kind=='all' else ('P',)
        for other in comparators:
            diff = aps['M']-aps[other]
            intervals.append((kind,'M',other,diff[0],*np.quantile(diff[1:],[.025,.975])))
    summary = pd.DataFrame(metrics,columns='subset method n events prevalence AP tp fp fn precision recall empty_draws'.split())
    table = pd.DataFrame(intervals,columns='subset left right difference lo hi'.split())
    summary.to_csv(out/'metrics.csv',index=False)
    table.to_csv(out/'intervals.csv',index=False)
    print(summary.to_string(index=False))
    print(table.to_string(index=False))


def run(out):
    out.mkdir(exist_ok=False)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    days,state,exo,flow = [raw[k][order] for k in ('days','state','exo','zone')]
    frames = []
    for f in range(3):
        saved = np.load(ROOT/f'e1353/fold{f}.npz')
        train = np.load(ROOT/f'e1352/fold{f}.npz')['train']
        model = joblib.load(ROOT/f'e1352/model{f}.joblib')
        upper = joblib.load(ROOT/f'e1322/models{f}.joblib')[1][4]
        table = {}
        for date in np.unique(saved['dates']):
            d = days.searchsorted(date)
            assert train[-1]<days[d-2]<days[d-1]<date
            for i in (d-2,d-1,d):
                if i not in table:
                    table[i] = score_day(i,state,exo,flow,model,upper)
            thresholds = np.quantile(abs(np.concatenate([table[d-2],table[d-1]])),.95,axis=0)
            p = table[d]
            sel = saved['dates']==date
            old_t = saved['u'][sel,None]+np.arange(1,9)
            np.testing.assert_equal(np.unique(old_t),TIMES)
            np.testing.assert_equal(saved['reset'][1,sel]-state[d,old_t,4],p[old_t-TIMES[0],0])
            frame = pd.DataFrame(p,columns=METHODS)
            frame['fold'],frame['date'],frame['t'] = f,date,TIMES
            frame['change'] = state[d,TIMES+1,4]-state[d,TIMES,4]
            for k,name in enumerate(METHODS):
                frame['threshold_'+name] = thresholds[k]
            frames.append(frame)
    full = pd.concat(frames,ignore_index=True)
    assert len(full)==2268 and not full.duplicated(['date','t']).any()
    full.to_csv(out/'transitions.csv',index=False)
    analyze(full,out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1354')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    smoke() if args.smoke else run(args.out)
