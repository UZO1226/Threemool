"""Audit pooling effects, factual-input probabilities and union alarms."""
from pathlib import Path
import sys
import filecmp
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
folder=root/'e1282'
with np.load(folder/'records.npz') as z:
    if len(sys.argv)>2:
        replica=Path(sys.argv[2])
        with np.load(replica/'records.npz') as other:
            assert set(z.files)==set(other.files)
            for name in z.files:
                np.testing.assert_array_equal(z[name],other[name])
        for f in folder.iterdir():
            if f.suffix in ('.csv','.json'):
                assert filecmp.cmp(f,replica/f.name,shallow=False)
    y=(z['target'][...,2:]>2).any(-1)
    channels=z['paths'][...,2:]>2
    ranks=channels.any(-1).mean(axis=3)
    p=(z['p_path'][...,2:]>2).any(-1).mean(1)
    with np.load(root/'e1281/forecasts.npz') as old:
        np.testing.assert_array_equal(old['days'],z['days'])
        np.testing.assert_array_equal(old['starts'],z['starts'])
        ix=list(old['arms']).index('air')
        logged=(old['paths'][ix,...,2:]>2).any(-1).mean(2).reshape(y.shape)
    rows=[]
    def row(name,q):
        rows.append(dict(arm=name,brier=np.square(q-y).mean(),prob=q.mean(),alarms=(q>=.5).sum(),
                         hits=((q>=.5)&y).sum()))
    for i,a in enumerate('AC'):
        for j in range(5):
            row(a+str(j+1),ranks[i,:,j])
        row(a,ranks[i].mean(1))
    row('P',p)
    row('recorded_air',logged)
    row('Z',np.zeros_like(y,float))
    row('R',z['history_freq'][...,1])
    row('H',np.broadcast_to((z['initial'][:,2:]>2).any(-1)[:,None],y.shape).astype(float))
    for i,arm in enumerate('AC'):
        component=np.square(ranks[i]-y[:,None,:]).mean()
        pooled=np.square(ranks[i].mean(1)-y).mean()
        spread=ranks[i].var(1).mean()
        np.testing.assert_allclose(component-pooled,spread,atol=1e-14)
        print(arm,'mean individual Brier, pooled, variance',component,pooled,spread)
    table=pd.DataFrame(rows)
    table.to_csv(Path(sys.argv[1])/'review_pool.csv',index=False)
    union=ranks[0].mean(1)>=.5
    per_channel=channels[0].mean((1,2))>=.5
    only=union&~per_channel.any(-1)
    channel_hits=per_channel & (z['target'][...,2:]>2)
    print(table.round(5).to_string(index=False))
    print('actual rate',y.mean(),'union only',only.sum(),'hits',sum(y[only]),'hits with correct channel',(channel_hits.any(-1)&union&y).sum())
    q=z['schedules'][0]
    actual=z['actual_flow']
    print('individual path zone MAE',np.abs(q-actual[:,None]).mean((0,1,2)))
    print('mean path zone MAE',np.abs(q.mean(1)-actual).mean((0,1)))
    print('hold zone MAE',np.abs(z['previous'][:,None]-actual).mean((0,1)))
    print('unique library days',len(np.unique(z['selected'])),'last quarter share',(z['selected']>=63).mean())
    dif=(np.square(ranks[0].mean(1)-y)-np.square(p-y)).reshape(29,-1).mean(1)
    loo=(dif.sum()-dif)/28
    print('A-P days better,worse',sum(dif<0),sum(dif>0),'delete-one range',min(loo),max(loo))
