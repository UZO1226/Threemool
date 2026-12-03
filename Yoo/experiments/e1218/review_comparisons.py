"""Review comparisons for fixed membership, with calendar-block intervals."""
import runpy
import numpy as np
import pandas as pd
from ensemble import HERE, OUT, GROUPS, old, allowed_days
daily = runpy.run_path(str(HERE/'report.py'))['daily']

def main():
    dates = np.array(allowed_days())
    weights = runpy.run_path(str(HERE.parent/'e1121/report.py'))['weights'](dates)
    rows, individuals = [], []
    for world in old.WORLDS:
        for group,seeds in GROUPS.items():
            with np.load(OUT/f'{world}_{group}_full.npz') as z:
                np.testing.assert_equal(z['day'],np.repeat(dates,5))
                full = daily(z['values'])
            with np.load(OUT/f'{world}_{group}_frozen.npz') as z:
                frozen = daily(z['values'])
            members = []
            for seed in seeds:
                with np.load(old.root/f'e1210/{world}_{seed}.npz') as z:
                    np.testing.assert_equal(z['days'],dates)
                    np.testing.assert_equal(z['arms'][[0,2,6]],['full_zero','full_native','record'])
                    v = z['values']
                    member, prior, record = [daily(v[i,...,:3]) for i in [2,0,6]]
                members.append(member)
                baseline = member.mean(0)
                individuals.append([world,group,seed,*baseline,(full.mean(0)<=baseline).all()])
            for ref,other in [('members',np.mean(members,axis=0)),('record',record),('prior',prior),('frozen',frozen)]:
                draws = weights @ (full-other)
                for k,metric in enumerate(['air','nh4','do']):
                    rows.append([world,group,ref,metric,draws[0,k],*np.percentile(draws[1:,k],[2.5,97.5])])
    stats = pd.DataFrame(rows,columns='world group ref metric delta lo hi'.split())
    stats.to_csv(HERE/'review_intervals.csv',index=False)
    inds = pd.DataFrame(individuals,columns='world group seed air nh4 do dominated'.split())
    inds.to_csv(HERE/'review_members.csv',index=False)
    print(stats.round(1).to_string(index=False))
    print(inds.groupby(['world','group']).dominated.sum())

if __name__=='__main__':
    main()
