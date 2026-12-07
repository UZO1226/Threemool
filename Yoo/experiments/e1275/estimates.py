"""Validate the online decisions, physical commands and exposure, then aggregate by date."""
import csv
import os
from pathlib import Path
import numpy as np

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1275_OUT',root/'e1275'))
comparators = ('full5', 'linked_A', 'full5_M', 'one', 'shift')


def paired(a, b, idx):
    x, y = a[idx].mean(axis=-2), b[idx].mean(axis=-2)
    result = x-y
    result[...,0] = 100*(x[...,0]/y[...,0]-1)
    return result


def save(name, rows):
    with (out/name).open('x') as file:
        writer = csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    from reachable import base
    with np.load(root/'e1260/locked.npz') as z:
        days, blocks = z['days'][23:], z['blocks'][23:]
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(blocks==k) for k in np.unique(blocks)]
    idx = np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    omit = np.array([np.delete(np.arange(90),k) for k in range(90)])
    records = base.experiment.load_development(None)[1]
    init_n = np.repeat([records[d]['state'][0,0] for d in days],5)
    init_a = np.repeat([records[d]['air'][0] for d in days],5)
    daily, effects, switches = [], [], []
    for world in ('v11','past148'):
        values = {}
        gates = {}
        for arm in ('full5_M','linked_A','full5','reachable','one','shift'):
            new = arm in ('reachable','one','shift')
            path = out/f'{world}_{arm}.npz' if new else root/'e1274'/f'{world}_{arm}_track.npz'
            with np.load(path) as z:
                tr, lim = z['trace'], z['limits']
                np.testing.assert_array_equal(days,z['day'])
            assert tr.shape[:2] == (450,95)
            flow, nh, do, cmd, proposal, internal = tr[:,:,:6].transpose(2,0,1)
            if arm == 'full5_M':
                reference = tr.copy()
                expected_limits = lim.copy()
            np.testing.assert_array_equal(lim,expected_limits)
            if new:
                restore = tr[:,:,6].astype(bool)
                n = np.column_stack((init_n,nh[:,:-1])).astype(np.float32).astype(float)
                prior_flow = np.column_stack((init_a,flow[:,:-1]))
                steps = np.maximum(1,np.ceil((lim[1]-prior_flow)/lim[2])) if arm=='reachable' else 1
                window = (np.arange(95)>=24) & (np.arange(95)<88)
                expected = (n+steps*np.maximum(0,np.diff(n,prepend=n[:,:1]))>=4) & window
                if arm=='shift':
                    expected = np.zeros_like(restore)
                    expected[:,24:88] = np.roll(gates['reachable'][:,24:88],32,axis=1)
                np.testing.assert_array_equal(restore,expected)
                gates[arm] = restore
                prefix = np.cumsum(restore,axis=1)==0
                np.testing.assert_array_equal(tr[:,:,:6][prefix],reference[prefix])
                tgt = np.where(window & ~restore,3.35,3.2)
                prior_internal = np.column_stack((init_a,internal[:,:-1]))
                inc = 4000*np.diff(n,prepend=n[:,:1])+1600*(n-tgt)
                np.testing.assert_allclose(proposal,np.clip(prior_internal+inc,0,9000),atol=1e-8,rtol=0)
                np.testing.assert_allclose(internal,np.clip(proposal+(flow-cmd),0,9000),atol=1e-8,rtol=0)
                lo, hi = np.full_like(flow,lim[0]), np.full_like(flow,lim[1])
                lo[:,1:] = np.maximum(lo[:,1:],flow[:,:-1]-lim[3])
                hi[:,1:] = np.minimum(hi[:,1:],flow[:,:-1]+lim[2])
                diff = np.diff(flow)[:,:-1]
                lo[:,2:] = np.where(diff>lim[4]+1e-9,np.maximum(lo[:,2:],flow[:,1:-1]-lim[4]),lo[:,2:])
                hi[:,2:] = np.where(diff< -lim[5]-1e-9,np.minimum(hi[:,2:],flow[:,1:-1]+lim[5]),hi[:,2:])
                np.testing.assert_allclose(flow,np.clip(cmd,lo,hi),atol=1e-8,rtol=0)
                switches.append(dict(world=world,arm=arm,restored=int(restore.sum()),
                                     eligible=450*64,paths=int(restore.any(1).sum()),
                                     shared_with_candidate=int((restore & gates['reachable']).sum())))
            v = np.stack([flow.sum(1)/4,15*(nh>4).sum(1),15*(do>2).sum(1)],axis=-1).reshape(90,5,3).mean(1)
            values[arm] = v
            for d,row in zip(days,v):
                daily.append(dict(world=world,arm=arm,date=d,air=row[0],nh4=row[1],do=row[2]))
        for name in comparators:
            a,b = values['reachable'],values[name]
            point = paired(a,b,np.arange(90))
            low,high = np.percentile(paired(a,b,idx),[2.5,97.5],axis=0)
            omitted = paired(a,b,omit)
            for j,key in enumerate(('air','nh4','do')):
                effects.append(dict(world=world,baseline=name,metric=key,delta=point[j],low=low[j],
                                    high=high[j],omit_low=omitted[:,j].min(),omit_high=omitted[:,j].max()))
        print(world,'decisions, reference prefixes, PI states and applied commands checked',flush=True)
    save('daily.csv',daily)
    save('effects.csv',effects)
    save('switches.csv',switches)


if __name__=='__main__':
    main()
