"""Count baseline onsets in the alarm window and compare paired simulated days."""
import csv
import os
from pathlib import Path
import numpy as np

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1269_OUT',root/'e1269'))
metrics = ('air_m3','nh4_min','do_min')


def daily_values(trace):
    air = trace[:,:,0].sum(1)*0.25
    nh = (trace[:,:,1]>4).sum(1)*15
    do = (trace[:,:,2]>2).sum(1)*15
    return np.column_stack([air,nh,do]).reshape(-1,5,3).mean(1)


def save(name, rows):
    with (out/name).open('x') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    with np.load(root/'e1260/locked.npz') as data:
        days, blocks = data['days'][23:], data['blocks'][23:]
    rng = np.random.default_rng(0)
    draws = np.column_stack([rng.choice(ix,(3000,len(ix))) for ix in
                             [np.where(blocks==b)[0] for b in np.unique(blocks)]])
    daily, effects, alarms = [],[],[]
    for world in ('v11','past148'):
        with np.load(root/'e1268'/f'{world}.npz') as archived:
            opened = archived['trace'][2]
            initial = archived['initial']
            events = archived['event']
            baseline = archived['trace'][0]
        past = np.column_stack((initial,baseline[:,:-1,1]))
        new = (past<=4)&(baseline[:,:,1]>4)
        eligible = np.flatnonzero(events>=0)
        values = {'open_oracle':daily_values(opened)}
        for arm in ('reference','trend','shift','oracle'):
            with np.load(out/f'{world}_{arm}.npz') as archive:
                np.testing.assert_array_equal(days,archive['day'])
                starts,trace = archive['start'],archive['trace']
            values[arm] = daily_values(trace)
            fired = np.flatnonzero(starts>=0)
            idx = np.arange(4)+starts[fired,None]
            hits = new[fired[:,None],idx].any(1)
            caught = (starts[eligible]>=0)&(starts[eligible]<=events[eligible])&(events[eligible]<starts[eligible]+4)
            prevented = trace[eligible,events[eligible],1]<=4
            alarms.append(dict(world=world,arm=arm,starts=len(fired),dates=len(np.unique(fired//5)),
                               hits=hits.sum(),false_alarms=(~hits).sum(),eligible=len(eligible),
                               caught=caught.sum(),exact=(starts[eligible]==events[eligible]-3).sum(),
                               below_at_original=prevented.sum()))
        for arm, val in values.items():
            for day,row in zip(days,val):
                daily.append(dict(world=world,arm=arm,day=day,**dict(zip(metrics,row))))
        for arm,ref in [('oracle','reference'),('trend','reference'),('shift','reference'),
                        ('trend','shift'),('oracle','open_oracle')]:
            delta = values[arm]-values[ref]
            low,hi = np.percentile(delta[draws].mean(1),[2.5,97.5],axis=0)
            for i,key in enumerate(metrics):
                effects.append(dict(world=world,arm=arm,ref=ref,metric=key,average=values[arm][:,i].mean(),
                                    delta=delta[:,i].mean(),low=low[i],high=hi[i]))
    for name, rows in [('daily.csv',daily),('effects.csv',effects),('alarms.csv',alarms)]:
        save(name,rows)


if __name__=='__main__':
    main()
