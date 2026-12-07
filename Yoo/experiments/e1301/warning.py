"""One-hour, within-facility evaluation of an adjacent ammonium sensor."""
import csv
import io
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SOURCE = Path('/home/jio/fcsrl_src/results/external-data-scout-20261201/Hofen/N2OEmissionsOperatingDataHofen.zip')
OUT = Path(os.getenv('E1301_OUT', '/home/jio/fcsrl_src/results/e1301'))
LANES = ('21', '22')
EVAL_START = pd.Timestamp('2021-07-01')


def sensors():
    records = []
    with ZipFile(SOURCE) as archive, archive.open('raw_data/qgl_hof_raw.csv') as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig')):
            raw_stamp = pd.Timestamp(row['_time'])
            stamp = raw_stamp.round('h')
            if stamp.year >= 2022:
                break
            assert abs(raw_stamp - stamp) < pd.Timedelta(seconds=1)
            records.append([stamp, *(row[f'_f_nh4_s{lane}_z1_cal'] for lane in LANES)])
    data = pd.DataFrame(records, columns=['time', *LANES]).set_index('time')
    assert data.index.is_monotonic_increasing and data.index.is_unique
    return data.apply(pd.to_numeric, errors='raise').asfreq('h')


def windows(data, lane):
    other = next(k for k in LANES if k != lane)
    x, z = data[lane], data[other]
    frame = pd.DataFrame(dict(x=x, dx=x.diff(), z=z, dz=z.diff(), future=x.shift(-1)))
    valid_values = pd.concat([x, x.shift(), x.shift(-1), z, z.shift()], axis=1)
    ok = np.isfinite(valid_values).all(axis=1) & (valid_values >= 0).all(axis=1)
    split = pd.Series(np.select([x.index.year == 2020, x.index < EVAL_START],
                                ['fit','cal'], default='eval'), index=x.index)
    frame['split'] = split
    frame['event'] = (frame.future > 4).astype(int)
    ok &= (x <= 4) & (split == split.shift()) & (split == split.shift(-1))
    return frame.loc[ok].copy()


def threshold(scores, labels):
    neg = np.sort(np.asarray(scores)[np.asarray(labels) == 0])[::-1]
    if not len(neg):
        raise ValueError('No negative windows for a false alarm budget')
    return np.nextafter(neg[len(neg)//20], np.inf)


def main():
    data = sensors()
    predictions, coefficients, metrics, errors = [], [], [], []
    weeks = (pd.Timestamp('2021-12-31') - EVAL_START).days//7 + 1
    draws = np.random.default_rng(0).integers(weeks, size=(3000,weeks))
    for lane in LANES:
        frame = windows(data, lane)
        fit = frame[frame.split == 'fit']
        frame['slope'] = frame.x + frame.dx
        for name, cols in [('own',['x','dx']), ('peer',['x','dx','z','dz'])]:
            scale = StandardScaler().fit(fit[cols])
            model = LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-9)
            model.fit(scale.transform(fit[cols]),fit.event)
            assert model.n_iter_[0] < 1000
            frame[name] = model.predict_proba(scale.transform(frame[cols]))[:,1]
            for j,col in enumerate(cols):
                coefficients.append((lane,name,col,scale.mean_[j],scale.scale_[j],
                                     model.coef_[0,j],model.intercept_[0]))
        cal, test = (frame[frame.split == k] for k in ('cal','eval'))
        for name in ['own','peer','slope']:
            for rule, src in [('calibrated',cal),('matched',test)]:
                cutoff = threshold(src[name],src.event)
                alarm = test[name] >= cutoff
                metrics.append((lane,name,rule,len(test),int(test.event.sum()),cutoff,
                                int((alarm & (test.event==1)).sum()),int((alarm & (test.event==0)).sum())))
        loss = (test[['own','peer']].sub(test.event,axis=0))**2
        delta = loss.peer-loss.own
        week = (test.index.normalize()-EVAL_START).days//7
        sums = np.bincount(week,weights=delta,minlength=weeks)
        counts = np.bincount(week,minlength=weeks)
        denom = counts[draws].sum(axis=1)
        assert (denom>0).all()
        lo,hi = np.percentile(sums[draws].sum(axis=1)/denom,[2.5,97.5])
        errors.append((lane,len(fit),len(cal),len(test),loss.own.mean(),loss.peer.mean(),delta.mean(),lo,hi))
        predictions.append(frame.assign(lane=lane).reset_index())
    pd.concat(predictions).to_csv(OUT/'predictions.csv.gz',index=False,mode='x')
    for name,rows,columns in [
        ('models',coefficients,'lane model feature center scale coefficient intercept'),
        ('alarms',metrics,'lane method rule n events cutoff tp fp'),
        ('brier',errors,'lane fit cal eval own peer delta lo hi')]:
        table=pd.DataFrame(rows,columns=columns.split())
        table.to_csv(OUT/f'{name}.csv',index=False,mode='x')
        if name!='models': print(table.to_string(index=False))


if __name__=='__main__':
    assert threshold([1,1,2],[0,0,1])>1
    dates=pd.date_range('2020-12-31 20:00',periods=12,freq='h')
    sample=pd.DataFrame({'21':2.,'22':2.},index=dates)
    sample.loc[dates[8],'22']=np.nan
    assert list(windows(sample,'21').index)==list(dates[[1,2,5,6,7,10]])
    if sys.argv[1:]!=['smoke']: main()
