"""Recalculate review contrasts from paired flow and concentration paths."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def audit(root, replica, output):
    rows = []
    for world in ('v11', 'past148'):
        name = world + '.npz'
        with np.load(root/name) as raw, np.load(replica/name) as rerun:
            assert set(raw.files) == set(rerun.files)
            for key in raw:
                np.testing.assert_array_equal(raw[key], rerun[key])
            flow, state, dates, blocks = (raw[k] for k in ('flow','states','days','blocks'))
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks)
                                for g in [np.flatnonzero(blocks==b)]])
        for i, scale in enumerate((0,.5,1)):
            log, guard, uni = flow[i]
            assert (uni < log).all()
            nh = state[i,...,0]
            do = state[i,...,2:].max(axis=-1)
            row = dict(world=world,scale=scale, cut_pct=100*(guard < log-1e-9).mean(),
                       allocation_gap=np.abs(guard-uni).mean(), flow_mean=log.mean(),
                       nh_down_pct=100*(nh[2]<nh[0]-1e-6).mean(), do_up_pct=100*(do[2]>do[0]+1e-6).mean())
            for col, levels, limit in [('nh', nh,4), ('do',do,2)]:
                mins = 15*(levels>limit).sum(axis=-1)
                diff = (mins[2]-mins[0]).mean(axis=1)
                row[col+'_UL'] = diff.mean()
                row[col+'_low'],row[col+'_high'] = np.quantile(diff[draws].mean(axis=1),[.025,.975])
                for arm,label in enumerate(('L','G','U')):
                    row[col+'_'+label] = mins[arm].mean()
                if col=='nh':
                    row['nh_GL_member_sd'] = (mins[1]-mins[0]).std(axis=1).mean()
            rows.append(row)
            if i==2 and world=='v11':
                k,=np.flatnonzero(np.char.endswith(dates.astype(str),'09-27'))
                for j in (0,2):
                    print(world,dates[k],j,'NH4 minutes',15*(nh[j,k]>4).sum(-1),'max',nh[j,k].max(-1))
    for f in ('daily.csv','effects.csv','gates.csv'):
        assert (root/f).read_bytes()==(replica/f).read_bytes()
    df=pd.DataFrame(rows)
    df.to_csv(output,index=False)
    print(df.round(3).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('root','replica','output'): parser.add_argument(key,type=Path)
    audit(**vars(parser.parse_args()))
