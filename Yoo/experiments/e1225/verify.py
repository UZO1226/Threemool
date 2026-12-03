"""Audit CKA using double-centered sample Gram matrices and stored checkpoint outputs."""
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from geometry import OUT,TABLES,old


def gram_vector(z):
    z=z.reshape(-1,z.shape[-1]).astype(float)
    k=z@z.T
    centered=k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
    return centered.ravel()/np.linalg.norm(centered)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    pairs=pd.read_csv(TABLES/'pairs.csv').set_index(['arm','period','normalization','a','b'])
    summary=pd.read_csv(TABLES/'summary.csv').set_index(['period','normalization'])
    assert len(pairs)==224 and pairs.index.is_unique and len(summary)==4
    with np.load(old.root/'e1212/past148_observations.npz') as ref:
        real=ref['real'].reshape(33,5,95,13)[:,0,1:93].copy()
        days=ref['days']
    common=old.load('frozen',0).obs_normalizer
    gaps={}
    for arm in ('full','frozen'):
        reps=[]
        air=[]
        for seed in range(8):
            agent=old.load(arm,seed)
            with np.load(OUT/f'{arm}_{seed}.npz') as z:
                np.testing.assert_array_equal(days,z['days'])
                selected=real[:,::13].reshape(-1,13)
                for mode,norm in [('common',common),('native',agent.obs_normalizer)]:
                    features=agent.policy_input(agent._t(norm(selected))).cpu().numpy()
                    np.testing.assert_allclose(features[:,13:],z[mode][:,::13].reshape(len(features),-1),atol=2e-6,rtol=1e-6)
                reps.append({mode:z[mode] for mode in ['common','native']})
                air.append(z['air'])
            with np.load(old.root/f'e1212/past148_{seed}.npz') as ref:
                np.testing.assert_allclose(ref['commands'][['full','frozen'].index(arm),3].reshape(33,5,95)[:,0,1:93],air[-1],rtol=0,atol=.04)
        for period,s in [('early',slice(None,16)),('late',slice(16,None))]:
            for mode in ['common','native']:
                vectors=np.stack([gram_vector(x[mode][s]) for x in reps])
                matrix=vectors@vectors.T
                for i,j in combinations(range(8),2):
                    row=pairs.loc[arm,period,mode,i,j]
                    np.testing.assert_allclose(row.cka,matrix[i,j],rtol=0,atol=2e-12)
                    np.testing.assert_allclose(row.air_gap,abs(air[i][s]-air[j][s]).mean())
                gaps[arm,period,mode]=matrix[np.triu_indices(8,1)]
    for period,mode in summary.index:
        full=gaps['full',period,mode]
        frozen=gaps['frozen',period,mode]
        row=summary.loc[period,mode]
        np.testing.assert_allclose([row.full,row.frozen,row.median_difference],np.median([full,frozen,full-frozen],axis=1))
        assert row.positive==sum(full>frozen) and row.passes==(np.median(full-frozen)>=.05)
    print('Verified 16 checkpoints, 224 pair CKAs from sample Gram matrices, proposal gaps and four gates.')


if __name__=='__main__':
    main()
