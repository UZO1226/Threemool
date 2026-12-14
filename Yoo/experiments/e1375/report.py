"""Verify executed actions against endpoint trajectories and compare the locked arms."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('out', type=Path)
out = parser.parse_args().out
lock = json.loads((out/'air_lock.json').read_text())
cal_days = pd.date_range('2021-08-26', periods=12).strftime('%Y-%m-%d').tolist()
days = (pd.date_range('2021-09-07', periods=9).strftime('%Y-%m-%d').tolist()
        + pd.date_range('2021-09-23', periods=8).strftime('%Y-%m-%d').tolist())
metrics = ['air_m3', 'nh4_pp', 'do_pp', 'cost']
keys = ['air', 'nh4', 'do', 'v_nh4', 'v_do', 'used']


def label(v):
    return f'offset_{round(10*v):+d}'


@lru_cache(maxsize=32)
def read(phase, name, arm):
    with np.load(out / phase / f'{name}_{arm}.npz') as z:
        data = dict(z)
    dates = days if phase == 'assessment' else cal_days
    np.testing.assert_array_equal(data['day'], np.repeat(dates, 5))
    np.testing.assert_array_equal(data['member'], np.tile(np.arange(5), len(dates)))
    for k in keys:
        assert data[k].shape == (5*len(dates),95) and np.isfinite(data[k]).all()
    np.testing.assert_array_equal(data['v_nh4'],data['nh4']>4)
    np.testing.assert_array_equal(data['v_do'],data['do']>2)
    assert data['air'].min()>=0 and data['air'].max()<=9000
    return data


def daily(data):
    nh4, do = [data[k].sum(1) for k in ('v_nh4','v_do')]
    episode = np.column_stack((.25*data['air'].sum(1),100*nh4/95,100*do/95,nh4+do))
    return episode.reshape(-1,5,4).mean(1)


def percentile(v):
    rng = np.random.default_rng(0)
    totals = 0.
    for part in [v[:9],v[9:]]:
        n = len(part)
        starts = rng.integers(n, size=(10000, (n+2)//3))
        draws = ((starts[:,:,None]+np.arange(3))%n).reshape(10000,-1)[:,:n]
        totals = totals + part[draws].sum(1)
    return np.percentile(totals/len(v),[2.5,97.5],axis=0)


def validate_lock(name,cfg):
    grid = {}
    for i in range(-4,5):
        offset = i/10
        data = read('cal',name,label(offset))
        grid[offset] = data['air'].mean()*23.75
        np.testing.assert_allclose(grid[offset],cfg['grid'][str(offset)],rtol=0,atol=1e-8)
    target = lock['target']
    near = sorted(grid,key=lambda k:(abs(grid[k]-target),abs(k),k))[0]
    assert cfg['nearest'] == near
    below = [k for k in grid if grid[k]<=target]
    above = [k for k in grid if grid[k]>=target]
    if not below or not above:
        assert cfg['pair'] is None
        return
    lo=min(below,key=lambda k:(target-grid[k],abs(k),k))
    hi=min(above,key=lambda k:(grid[k]-target,abs(k),k))
    pair = cfg['pair']
    assert (lo,hi) == (pair['lower_offset'],pair['upper_offset'])
    w = (target-grid[lo])/(grid[hi]-grid[lo]) if grid[hi]!=grid[lo] else 0.
    np.testing.assert_allclose(w,pair['upper_weight'],atol=1e-10,rtol=0)
    # The exact stored endpoints define the numerical boundary of the floor schedule.
    w = pair['upper_weight']
    mask = np.array([int((i+1)*w)>int(i*w) for i in range(5*len(days))])
    executed = read('assessment',name,'mixture')
    np.testing.assert_array_equal(executed['offset'],np.where(mask,hi,lo))
    low, high = [read('assessment',name,label(v)) for v in (lo,hi)]
    for key in keys:
        np.testing.assert_allclose(executed[key],np.where(mask[:,None],high[key],low[key]),atol=1e-8,rtol=0)


cal_reference = read('cal','abac_shield','nominal')
np.testing.assert_allclose(cal_reference['air'].mean()*23.75,lock['target'],atol=1e-8,rtol=0)
reference = daily(read('assessment','abac_shield','nominal'))
rows, paired, actor = [], [], []
shield_status = 'outside_calibration_range'
for name,cfg in lock['controllers'].items():
    validate_lock(name,cfg)
    arms = {'nominal':label(0),'nearest':label(cfg['nearest'])}
    if cfg['pair']:
        arms['mix'] = 'mixture'
    for arm,file in arms.items():
        value = daily(read('assessment',name,file))
        diff = value-reference
        pct = 100*diff[:,0].mean()/reference[:,0].mean()
        rows.append(dict(controller=name,mode=arm,air_gap_pct=pct,
                         **dict(zip(metrics,diff.mean(0)))))
        if arm!='mix':
            continue
        if name.startswith('fcsrl'):
            actor.append((pct,diff))
        else:
            lower,upper=percentile(-diff)
            shield_status = ('air_mismatch' if abs(pct)>1 else
                             'supported' if upper[1]<0 and upper[2]<=0 else 'quality_gate_failed')
        for day,v in zip(days,diff):
            paired.append(dict(controller=name,date=day,**dict(zip(metrics,v))))

all_bracketed=len(actor)==5
air_ok=all_bracketed and all(abs(pct)<=1 for pct,_ in actor)
status='outside_calibration_range'
result=dict(fcsrl_bracketed=len(actor), fcsrl_within_air=sum(1 for pct,_ in actor if abs(pct)<=1),
            n_seeds=5, shield_vs_plain=shield_status)
intervals=[]
if all_bracketed:
    values=np.mean([v for _,v in actor],axis=0)
    lower,upper=percentile(values)
    status='air_mismatch' if not air_ok else 'supported' if upper[1]<0 and upper[2]<=0 else 'quality_gate_failed'
    intervals.extend(dict(contrast='mixed_fcsrl_minus_abac_shield',metric=k,mean=m,lo=a,hi=b)
                     for k,m,a,b in zip(metrics,values.mean(0),lower,upper))
if lock['controllers']['abac_plain']['pair']:
    values=reference-daily(read('assessment','abac_plain','mixture'))
    lower,upper=percentile(values)
    intervals.extend(dict(contrast='abac_shield_minus_mixed_plain',metric=k,mean=m,lo=a,hi=b)
                     for k,m,a,b in zip(metrics,values.mean(0),lower,upper))
result['primary']=status
pd.DataFrame(rows).to_csv(out/'controller_differences.csv',index=False)
pd.DataFrame(paired,columns=['controller','date',*metrics]).to_csv(out/'paired_daily.csv',index=False)
pd.DataFrame(intervals,columns=['contrast','metric','mean','lo','hi']).to_csv(out/'intervals.csv',index=False)
(out/'verdict.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
