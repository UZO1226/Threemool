"""Summarize paired factorial replays and check recorded-input support."""
from itertools import permutations
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from swap import HERE, ROOT, T, OUT

FACTORS = ['start','exo','fractions']


def decompose(value):
    # Last axis is the bit-coded subset of right-day factors.
    phi = np.zeros((*value.shape[:-1],3))
    for order in permutations(range(3)):
        cell=0
        for factor in order:
            nxt = cell|(1<<factor)
            phi[...,factor] += (value[...,nxt]-value[...,cell])/6
            cell=nxt
    np.testing.assert_allclose(phi.sum(-1),value[...,7]-value[...,0],atol=1e-12)
    return phi


def outside(inputs):
    train, dev, env, _ = T.base.world('raw')
    recorded = []
    for day in list(train)+list(dev):
        row=env.day_data[day]
        zones=row['zone'][:95]
        prev=row['zone'][np.maximum(np.arange(95)-1,0)]
        recorded.append(np.c_[row['state'][:95],row['exo'][:95],zones/1000,prev/1000])
    recorded=np.stack(recorded)
    scale=recorded.reshape(-1,24).std(0)
    mask=scale>1e-8
    recorded=recorded[:,:,mask]/scale[mask]
    distances=[]
    for i,day in enumerate(recorded):
        other=np.delete(recorded,i,axis=0).reshape(-1,mask.sum())
        distances.extend(cKDTree(other).query(day)[0])
    threshold=np.quantile(distances,.99)
    tree=cKDTree(recorded.reshape(-1,mask.sum()))
    selected=inputs[...,mask]/scale[mask]
    dist=tree.query(selected.reshape(-1,mask.sum()))[0].reshape(inputs.shape[:-1])
    return (dist>threshold).mean(axis=(-1,-2)),threshold


def summarize(name, idx, v, per_member, phi):
    # v[pair,cell], per_member[pair,member,factor], phi[pair,factor].
    ix=np.flatnonzero(idx)
    if not len(ix):
        return [],dict(group=name,n=0,candidate=None)
    v,per_member,phi=v[ix],per_member[ix],phi[ix]
    total=v[:,7]-v[:,0]
    data=[]
    n=len(total)
    rng=np.random.default_rng(1101)
    start=rng.integers(n,size=(10000,(n+3)//4,1))
    blocks=((start+np.arange(4))%n).reshape(10000,-1)[:,:n]
    denom=total[blocks].mean(1)
    member_winners=per_member.mean(0).argmax(-1)
    candidate=None
    for j,factor in enumerate(FACTORS):
        value=phi[:,j]
        share=value.mean()/total.mean() if total.mean()!=0 else np.nan
        keep=np.abs(denom)>1e-12
        low,hi=np.quantile(value[blocks[keep]].mean(1)/denom[keep],[.025,.975]) if keep.any() else [np.nan,np.nan]
        l=(v[:,1<<j]-v[:,0]).mean()
        r=(v[:,7]-v[:,7^(1<<j)]).mean()
        wins=int(sum(member_winners==j))
        qualifies=bool(total.mean()>0 and np.quantile(denom,.025)>0 and
                       share>=2/3 and low>.5 and wins>=3 and l*r>0)
        if qualifies:
            candidate=factor
        data.append(dict(group=name,n=n,factor=factor,total=total.mean(),mean=value.mean(),
                         median=np.median(value),share=share,lo=low,hi=hi,denom_lo=np.quantile(denom,.025),
                         left_effect=l,right_effect=r,member_wins=wins,qualifies=qualifies))
    return data,dict(group=name,n=n,candidate=candidate)


def main():
    paths=[OUT/f'{s}.npz' for s in range(24401,24409)]
    metrics=[];jumps=[]
    for draw,path in enumerate(paths,24401):
        with np.load(path) as z:
            assert z['draw']==draw
            metrics.append(z['metrics']);jumps.append(z['jumps'])
            if draw==24401:
                left=z['left'];rights=z['rights']
                off,dist_cut=outside(z['inputs'])
            else:
                np.testing.assert_array_equal(left,z['left'])
                np.testing.assert_array_equal(rights,z['rights'])
    m=np.stack(metrics)
    # [draw, assignment, pair, cell, member]; neutral cancels in this target.
    cost=m[:,:,:,:,0,:,1]-m[:,:,:,:,1,:,1]
    value=cost.mean((0,4))
    member_phi=decompose(cost.mean(0)[:,:,:8].transpose(0,1,3,2))
    phi=member_phi.mean(2)
    peak=np.mean(jumps,axis=(0,4))
    diagnostics=np.stack([peak[...,0],peak[...,1],cost.std(-1).mean(0),off],axis=-1)
    cutoff=np.quantile(diagnostics[0][:,[0,7],:].reshape(-1,4),.95,axis=0)
    flag=(diagnostics>cutoff).any(-1)
    mixed=flag[:,:,1:7]
    clean=~mixed.any(-1)
    diagnostics_cols=['nh_jump','do_jump','member_sd','outside_frac']
    rows=[];audit=[];summaries=[];verdicts={}
    distance=pd.read_csv(ROOT/'e1100/pairs.csv').query("comparison=='4_to_5'").set_index('left').loc[left].distance.to_numpy()
    half=pd.read_csv(ROOT/'e1100/summary.csv').query("comparison=='4_to_5'").cutoff.item()/2
    for j,kind in enumerate(['matched','permuted']):
        groups={kind:np.ones(len(left),bool),kind+'_clean':clean[j]}
        if j==0:groups['tight']=distance<=half
        for name,idx in groups.items():
            data,info=summarize(name,idx,value[j],member_phi[j],phi[j])
            summaries.extend(data)
            verdicts[name]=info
        for i,(l,r) in enumerate(zip(left,rights[j])):
            for c in range(9):
                audit.append(dict(group=kind,left=l,right=r,cell=c,cost=value[j,i,c],
                                  flagged=flag[j,i,c],**dict(zip(diagnostics_cols,diagnostics[j,i,c]))))
            rows.append(dict(group=kind,left=l,right=r,clean=clean[j,i],common_gap=value[j,i,7]-value[j,i,0],
                             native_gap=value[j,i,8]-value[j,i,0],noise_gap=value[j,i,8]-value[j,i,7],**dict(zip(FACTORS,phi[j,i]))))
    verdict=dict(record_nn99=dist_cut,diagnostic_cutoffs=dict(zip(diagnostics_cols,cutoff)),
                 matched_flagged=int(mixed[0].sum()),matched_mixed_cells=int(mixed[0].size),
                 n_clean=int(clean[0].sum()),groups=verdicts)
    eligible=(mixed[0].mean()<.25 and clean[0].sum()>=12)
    nominated=verdicts['matched']['candidate']
    verdict['dominant']=nominated if eligible and nominated==verdicts['matched_clean']['candidate'] else None
    pd.DataFrame(rows).to_csv(OUT/'pairs.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'cells.csv',index=False)
    pd.DataFrame(summaries).to_csv(HERE/'effects.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(pd.DataFrame(summaries).to_string(index=False),json.dumps(verdict),sep='\n')


if __name__=='__main__':
    main()
