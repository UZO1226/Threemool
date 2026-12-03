"""Check all schedules against their parent trajectories and use a second process implementation."""
import itertools
import json
import numpy as np
import pandas as pd
from timing import HERE, NAMES, OUT, PERIODS, old


def main():
    split=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days=split['train'][148:161]+split['train'][168:188]
    _,data=old.load_development(None)
    levels=pd.read_csv(OUT/'levels.csv').set_index(['seed','world','period','arm'])
    scores=pd.read_csv(OUT/'scores.csv').set_index(['seed','world','period','comparator','mode'])
    scales=pd.read_csv(OUT/'scales.csv').set_index(['seed','world','period','pair','source'])
    assert all(t.index.is_unique for t in (levels,scores,scales))
    assert (len(levels),len(scores),len(scales))==(224,128,128)
    worst=0.
    for world,p in old.WORLDS.items():
        env=old.HistoryEnv({d:data[d] for d in days},old.fast.Dynamics(p/'surrogate.pkl'))
        for s in range(8):
            for period,folder in PERIODS.items():
                ep=list(itertools.product(days[:16] if period=='early' else days[16:],range(5)))
                key=(s,world,period)
                with np.load(OUT/f'{world}_{period}_{s}.npz') as z:
                    assert list(zip(z['day'],z['member']))==ep and tuple(z['arms'])==NAMES
                    v=z['values']
                assert v.shape==(7,len(ep),95,3) and np.isfinite(v).all()
                with np.load(folder/f'{world}_{s}.npz') as z:
                    np.testing.assert_allclose(v[[0,2]],z['values'][[2,1]],rtol=0,atol=1e-8)
                with np.load(old.root/f'e1243/review_bias/{world}_{period}_{s}.npz') as z:
                    np.testing.assert_allclose(v[1],z['values'],rtol=0,atol=1e-8)
                stats=np.zeros((7,3))
                for a,arm in enumerate(NAMES):
                    stats[a]=[v[a,:,:,0].sum()/4/len(ep),15*np.count_nonzero(v[a,:,:,1]>4)/len(ep),15*np.count_nonzero(v[a,:,:,2]>2)/len(ep)]
                    np.testing.assert_allclose(levels.loc[key+(arm,)],stats[a],atol=1e-8)
                for control,offset,name in [(1,3,'bias'),(2,5,'air')]:
                    original=v[[0,control],:,:,0]
                    totals=original.sum(axis=2)
                    target=totals.min(0)
                    factor=target/totals
                    np.testing.assert_allclose(v[offset:offset+2,:,:,0],original*factor[:,:,None],atol=1e-8,rtol=0)
                    error=np.abs(v[offset,:,:,0].sum(1)-v[offset+1,:,:,0].sum(1)).max()/4
                    worst=max(worst,error)
                    assert error<1e-6
                    for i,a in enumerate((0,control)):
                        np.testing.assert_allclose(scales.loc[key+(name,NAMES[a])],[*np.percentile(factor[i],[0,50,100]),factor[i].mean()],atol=1e-10)
                    for tag,a,b in [('matched',offset,offset+1),('native',0,control)]:
                        row=scores.loc[key+(name,tag)]
                        diff=stats[a]-stats[b]
                        np.testing.assert_allclose(row.iloc[:3].astype(float),diff,atol=1e-8)
                        assert row.passed==bool(np.all(diff[1:]<0))
                subset=v[:,[0,-1]].reshape(14,95,3)
                env.reset([ep[0],ep[-1]]*7)
                for t in range(95):
                    _,_,_,done,info=env.step(subset[:,t,0]/4500-1)
                    np.testing.assert_allclose(info['air'],subset[:,t,0],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,0],subset[:,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),subset[:,t,2],atol=1e-8,rtol=0)
                assert done
            print('verified',world,s,flush=True)
    print('Verified 32 raw files, 18480 episodes, 448 independent sklearn replays and 128 contrasts.')
    print('Largest within-pair volume discrepancy, m3:',worst)


if __name__=='__main__':
    main()
