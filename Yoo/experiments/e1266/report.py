"""Daily paired operating points, target effects and committee interactions."""
import csv
import os
from pathlib import Path
import numpy as np

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1266_OUT', root/'e1266'))
committees = [f'omit{i}' for i in range(5)]
metrics = ('air_pct','nh4_min','do_min')


def daily(folder, filename, days):
    with np.load(folder/filename) as z:
        offset = len(z['day']) - len(days)
        assert offset in (0,23)
        np.testing.assert_array_equal(z['day'][offset:], days)
        t = z['trace'][5*offset:]
    episode = np.column_stack((t[:,:,0].sum(1)/4, 15*(t[:,:,1]>4).sum(1), 15*(t[:,:,2]>2).sum(1)))
    return episode.reshape(len(days),5,3).mean(1)


def effect(a,b):
    d = a-b
    d[...,0] = 100*(a[...,0]/b[...,0]-1)
    return d


def save(name, rows):
    with (out/name).open('x') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    with np.load(root/'e1260/locked.npz') as z:
        use = z['blocks']>0
        days, blocks = z['days'][use], z['blocks'][use]
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(blocks==j) for j in range(1,5)]
    draw = np.concatenate([rng.choice(g,(3000,len(g))) for g in groups],axis=1)
    results, history, rates = [], [], []
    for world in ('v11','past148'):
        arms = {}
        for j in committees:
            arms[j] = (daily(root/'e1265', f'{world}_{j}.npz',days), daily(out,f'{world}_{j}_M.npz',days))
        arms['blind4'] = np.stack(list(arms.values())).mean(0)
        arms['full5'] = [daily(root/'e1265',f'{world}_full5{suffix}.npz',days) for suffix in ('','_M')]
        arms['linked'] = (daily(root/'e1258',f'{world}_A.npz',days), daily(root/'e1264',f'{world}_M.npz',days))
        def summaries(v):
            return np.vstack((v.mean(0),v[draw].mean(1),(v.sum(0)-v)/(len(v)-1)))
        values = {k:tuple(map(summaries,v)) for k,v in arms.items()}
        full = effect(values['full5'][1],values['full5'][0])
        for k,(a,m) in values.items():
            for label,ds in zip(('A','M'),arms[k]):
                for date,row in zip(days,ds):
                    history.append(dict(world=world,committee=k,target=label,date=date,
                                        **dict(zip(('air_m3','nh4_min','do_min'),row))))
            target = effect(m,a)
            team = effect(m,values['linked'][0])
            rates.append(dict(world=world,committee=k,team_pass=int(team[0,0]<=-1 and (team[0,1:]<=0).all())))
            for contrast, estimates in [('M_minus_A',target),('full_minus_committee_target_effect',full-target),
                                        ('M_minus_linked_A',team)]:
                lo,hi = np.quantile(estimates[1:3001],[.025,.975],axis=0)
                for i,metric in enumerate(metrics):
                    omit = estimates[3001:,i]
                    results.append(dict(world=world,committee=k,contrast=contrast,metric=metric,
                                        delta=estimates[0,i],low=lo[i],high=hi[i],loo_min=omit.min(),
                                        loo_max=omit.max(),min_if_drop=days[omit.argmin()],max_if_drop=days[omit.argmax()]))
    save('effects.csv', results)
    save('daily.csv', history)
    save('team.csv', rates)

if __name__ == '__main__':
    main()
