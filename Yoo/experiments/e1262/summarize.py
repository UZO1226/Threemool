"""Estimate prespecified paired directional effects with dates as the resampling unit."""
import csv
import numpy as np

from directional import experiment, out, worlds

root = experiment.root
fields = ('air_m3', 'nh4_minutes', 'do_minutes')


def write(name, rows):
    with (out/name).open('x') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    summaries, intervals, daily_rows, counts = [], [], [], []
    with np.load(root/'e1260/locked.npz') as lock:
        days, blocks = lock['days'], lock['blocks']
    keep = blocks > 0
    groups = [np.flatnonzero(blocks[keep] == k) for k in range(1, 5)]
    rng = np.random.default_rng(0)
    sample = np.concatenate([rng.choice(g, (3000, len(g))) for g in groups], axis=1)
    for world in worlds:
        sources = [('none',root/'e1261'/f'{world}.npz','A'), ('full',root/'e1258'/f'{world}_A.npz','trace'),
                   ('up',out/f'{world}_up.npz','trace'), ('down',out/f'{world}_down.npz','trace')]
        daily = {}
        for mode, path, key in sources:
            with np.load(path) as z:
                np.testing.assert_array_equal(days,z['day'])
                trace = z[key][np.repeat(keep,5)]
            values = np.stack((trace[:,:,0].sum(1)/4,(trace[:,:,1]>4).sum(1)*15,
                               (trace[:,:,2]>2).sum(1)*15),axis=1).reshape(-1,5,3).mean(1)
            daily[mode] = values
            for day, row in zip(days[keep],values):
                daily_rows.append(dict(world=world,mode=mode,day=day,**dict(zip(fields,row))))
            if mode in ('up','down'):
                actual, proposed, suggested = (trace[:,24:,i] for i in (0,3,4))
                expected = np.maximum(proposed,suggested) if mode=='up' else np.minimum(proposed,suggested)
                np.testing.assert_array_equal(actual,expected)
                counts.append(dict(world=world,mode=mode,steps=actual.size,
                                   recommended_up=int((suggested-proposed>1).sum()),
                                   recommended_down=int((suggested-proposed< -1).sum()),
                                   executed_up=int((actual-proposed>1).sum()),executed_down=int((actual-proposed< -1).sum())))
        comparisons = [('full','down'),('full','up'),('up','full'),('down','full'),
                       ('up','none'),('down','none'),('full','none')]
        effects = {}
        for mode, ref in comparisons:
            delta = daily[mode]-daily[ref]
            means = delta.mean(0)
            saving = -100*means[0]/daily[ref][:,0].mean()
            summaries.append(dict(world=world,mode=mode,reference=ref,saving_pct=saving,
                                  **dict(zip(fields,means)),passed=bool(saving>=1 and (means[1:]<=0).all())))
            effects[mode+'_minus_'+ref] = delta
        effects['interaction'] = daily['full']-daily['up']-daily['down']+daily['none']
        for contrast, delta in effects.items():
            lower, upper = np.quantile(delta[sample].mean(1),[.025,.975],axis=0)
            for field,mean,lo,hi in zip(fields,delta.mean(0),lower,upper):
                intervals.append(dict(world=world,contrast=contrast,metric=field,mean=mean,lower=lo,upper=hi))
    write('operations.csv',summaries)
    write('effects.csv',intervals)
    write('daily.csv',daily_rows)
    write('corrections.csv',counts)


if __name__=='__main__':
    main()
