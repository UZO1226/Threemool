"""Compare observed one-hour outcomes after matched cut and stable starts."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1294_OUT', ROOT/'e1294'))
METRICS = ['air_m3','relative_air_pp','nh_minutes','do_minutes','prior_air_m3',
           'initial_nh','initial_do','prior_nh_trend','prior_do_trend']


def choose(flow, quality):
    """Choose start indices using only previously measured and current quantities."""
    change = 100*(flow[:,4:92]/flow[:,3:91]-1)
    cut = (change>=-10-1e-10)&(change<=-2+1e-10)
    stable = abs(change)<=1+1e-10
    opposite = (cut[0]&stable[1])|(cut[1]&stable[0])
    prior = np.stack([flow[:,t-4:t].mean(1) for t in range(4,92)],axis=1)
    volume = opposite & (prior.max(0)<=1.10*prior.min(0))
    nh = volume & (abs(quality[0,4:92,0]-quality[1,4:92,0])<=.5)
    do = nh & (abs(quality[0,4:92,1]-quality[1,4:92,1])<=.25)
    starts = []
    for i in np.flatnonzero(do):
        t = int(i)+4
        if not starts or t>=starts[-1][0]+4:
            starts.append((t,int(np.flatnonzero(cut[:,i])[0])))
    return starts,[88,opposite.sum(),volume.sum(),nh.sum(),do.sum(),len(starts)]


def smoke():
    q = np.full((2,96),100.)
    w = np.ones((2,96,2))
    q[1,6:] = 95
    assert choose(q,w)[0] == [(6,1)]
    q[:,7:] = 30
    w[:,7:] = 10
    assert choose(q,w)[0][0] == (6,1)
    w[1,6,0] = 20
    assert choose(q,w)[0] == []


def run():
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order = np.argsort(z['days'])
        days = z['days'][order].astype('datetime64[D]')
        air = z['zone'][order].sum(-1)
        state = z['state'][order]
    assert len(np.unique(days)) == len(days) == 45 and np.all(air>0)
    water = np.stack((state[...,0],state[...,2:].max(-1)),axis=-1)
    assert np.isfinite(water).all() and np.isfinite(air).all()
    windows,counts = [],[]
    for k in range(22):
        idx = slice(2*k,2*k+2)
        d,f,w = days[idx],air[idx],water[idx]
        gap = int((d[1]-d[0]).astype(int))
        choices,stages = choose(f,w) if gap<=7 else ([],[0]*6)
        counts.append([k,*d,gap,*stages])
        for t,c in choices:
            after = f[:,t:t+4].sum(1)/4
            before = f[:,t-4:t].sum(1)/4
            minutes = (w[:,t+1:t+5]>[4,2]).sum(1)*15
            values = np.column_stack((after,100*(after/before-1),minutes,before,w[:,t],w[:,t]-w[:,t-4]))
            row = dict(pair=k,cut_day=d[c],stable_day=d[1-c],slot=t)
            for j,metric in enumerate(METRICS):
                row['cut_'+metric] = values[c,j]
                row['stable_'+metric] = values[1-c,j]
                row[metric] = values[c,j]-values[1-c,j]
            windows.append(row)
    cols = ['pair','cut_day','stable_day','slot']+[s+m for m in METRICS for s in ('cut_','stable_','')]
    win = pd.DataFrame(windows,columns=cols)
    groups = win.groupby('pair')[METRICS].mean().astype(float)
    stages = pd.DataFrame(counts,columns='pair first_day second_day calendar_gap slots opposite prior_air initial_nh initial_do kept'.split())
    summary = []
    num = len(groups)
    rng = np.random.default_rng(0)
    ids = rng.integers(num,size=(3000,num)) if num>=2 else None
    for metric in METRICS:
        vec = groups[metric].to_numpy()
        lo,hi = (np.percentile(vec[ids].mean(1),[2.5,97.5]) if ids is not None else (np.nan,np.nan))
        discord = win.loc[win[metric]!=0,'pair'].nunique()
        summary.append((metric,len(win),num,discord,vec.mean() if num else np.nan,lo,hi))
    results = pd.DataFrame(summary,columns='metric windows pairs discordant_pairs mean lo hi'.split()).set_index('metric')
    endpoints = results.loc[METRICS[:4]]
    adequate = len(win)>=30 and num>=10 and (endpoints.iloc[2:].discordant_pairs>=5).all()
    passed = adequate and (endpoints.iloc[:2].hi<0).all() and (endpoints.iloc[2:].hi<=0).all()
    OUT.mkdir(exist_ok=True)
    for name,table in [('windows',win),('stages',stages),('pair_means',groups.reset_index()),('estimates',results.reset_index())]:
        table.to_csv(OUT/(name+'.csv'),index=False,mode='x')
    print('unpaired last day',days[-1])
    print('stage totals',stages.iloc[:,4:].sum().to_dict())
    print(results.round(4).to_string())
    print('support sufficient',adequate,'joint pass',passed)
    for m in ('nh_minutes','do_minutes'):
        print(m,'windows with violations cut/stable',[(win[s+m]>0).sum() for s in ('cut_','stable_')])


if __name__=='__main__':
    smoke()
    if sys.argv[1:]!=['smoke']:
        run()
