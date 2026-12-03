"""Account for signed NH4 replay error along each archived path."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1207'))
from replay import allowed_days, old

SOURCE = old.root/'e1221'
OUT = Path(os.getenv('E1222_OUT', old.root/'e1222'))
TABLES = Path(os.getenv('E1222_TABLES', HERE))


def components(observed, simulated, post, measured_delta, cap):
    local_change = np.clip(observed[:, :-1] + measured_delta, 0, cap) - observed[:, :-1]
    direct = local_change - np.diff(observed, axis=1)
    feedback = post - simulated - local_change
    return direct.cumsum(1), feedback.cumsum(1)


def run(world, records):
    with np.load(SOURCE/f'{world}.npz') as z:
        days, members = z['day'], z['member']
        np.testing.assert_array_equal(days, np.repeat(allowed_days(), 5))
        np.testing.assert_array_equal(members, np.tile(np.arange(5), 33))
        observed = np.stack([records[d]['state'][:, 0] for d in days])
        simulated = z['features'][:, :, 0]
        post, cap = z['post'], z['cap'].item()
        direct, feedback = components(observed, simulated, post, z['measured'], cap)
        error = post - observed[:, 1:]
        np.testing.assert_allclose(direct + feedback, error, atol=1e-12, rtol=0)
        np.savez_compressed(OUT/f'{world}.npz', days=days, members=members, direct=direct,
                            feedback=feedback, error=error)
        rows = []
        for i, (day, member) in enumerate(zip(days,members)):
            hits = np.flatnonzero(post[i] == cap)
            times = [('6h',23), ('12h',47), ('end',94)]
            if len(hits):
                times.append(('entry',int(hits[0])))
            for period, t in times:
                rows.append(dict(world=world, day=day, member=member, period=period, steps=t+1,
                                 direct=direct[i,t], feedback=feedback[i,t], error=error[i,t]))
        return rows


def smoke():
    y = np.array([[1.,2.,2.]])
    x = np.array([[1.,3.]])
    post = np.array([[3.,3.]])
    direct, feedback = components(y,x,post,np.array([[4.,0.]]),3.)
    np.testing.assert_array_equal(direct,[[1.,1.]])
    np.testing.assert_array_equal(feedback,[[0.,0.]])


if __name__ == '__main__':
    smoke()
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    _, records = old.load_development(None)
    rows = [row for world in old.WORLDS for row in run(world,records)]
    paths = pd.DataFrame(rows)
    paths.to_csv(TABLES/'paths.csv',index=False)
    summary = paths.groupby(['world','member','period']).agg(
        dates=('day','size'), direct=('direct','mean'), feedback=('feedback','mean'), error=('error','mean')).reset_index()
    summary.to_csv(TABLES/'members.csv',index=False)
    noon = summary.query("period == '12h'").copy()
    noon['passes'] = (noon.error > 0) & (noon.feedback > noon.error/2)
    print(noon.to_string(index=False))
    print('qualifying at noon',noon.groupby('world').passes.sum().to_dict())
    print(paths.groupby(['world','period'])[['direct','feedback','error']].mean())
