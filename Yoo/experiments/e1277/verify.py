"""Check every physical limit, feedback update and controller input, then rebuild effects."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1277_OUT',root/'e1277'))
effects=pd.read_csv(out/'effects.csv')
event_table=pd.read_csv(out/'events.csv')
follow=pd.read_csv(out/'follow.csv')
for w in ('v11','past148'):
    with np.load(out/f'{w}.npz') as z:
        paths,keys,score,limits=z['paths'],z['keys'],z['score'],z['limits']
    with np.load(root/'e1275'/f'{w}_reachable.npz') as z:
        original=z['trace']
    with np.load(root/'e1276'/f'{w}.npz') as z:
        mask=z['keys'][:,1]<=83
        np.testing.assert_array_equal(keys,z['keys'][mask])
        np.testing.assert_array_equal(score,z['scores'][mask,3])
        np.testing.assert_array_equal(paths[:2,:,:4,:7],z['paths'][:,mask])
        excluded=(~mask).sum()
    row,start=keys.T
    np.testing.assert_array_equal(paths[0,:,:,:7],original[row[:,None],start[:,None]+np.arange(12)])
    for k,tr in enumerate(paths):
        before,last=original[row,start-2,0],original[row,start-1,0]
        past,now=[original[row,start-j,1].astype(np.float32).astype(float) for j in (2,1)]
        pi=original[row,start-1,5]
        for i in range(12):
            air,nh,do,cmd,raw,internal,restore,offered=tr[:,i].T
            inside=(start+i)<88
            h=np.maximum(1,np.ceil((limits[1]-last)/limits[2]))
            sw=(now+np.maximum(now-past,0)*h>=4)&inside
            if k>0 and i<4:
                sw[:]=False
            np.testing.assert_array_equal(restore,sw)
            target=np.where(inside&~sw,3.35,3.2)
            np.testing.assert_allclose(raw,np.clip(pi+4000*(now-past)+1600*(now-target),0,9000),atol=1e-8,rtol=0)
            lo=np.maximum(limits[0],last-limits[3]); hi=np.minimum(limits[1],last+limits[2])
            lo=np.where(last-before>limits[4]+1e-9,np.maximum(lo,last-limits[4]),lo)
            hi=np.where(before-last>limits[5]+1e-9,np.minimum(hi,last+limits[5]),hi)
            np.testing.assert_allclose(offered,hi if k==2 and i<4 else raw,atol=1e-8,rtol=0)
            np.testing.assert_allclose(air,np.clip(cmd,lo,hi),atol=1e-8,rtol=0)
            np.testing.assert_allclose(internal,np.clip(raw+air-cmd,0,9000),atol=1e-8,rtol=0)
            before,last,past,now,pi=last,air,now,nh.astype(np.float32).astype(float),internal
    for group,mask in [('all',np.ones(len(row),bool)),('high',score>=.25),('low',score<.25)]:
        for period,window in [('first',slice(0,4)),('later',slice(4,12)),('all',slice(0,12))]:
            for pair,i,j in [('R-P',2,0),('R-S',2,1),('P-S',0,1)]:
                x,y=paths[i,mask,window],paths[j,mask,window]
                def select(table):
                    return table[(table.world==w)&(table.group==group)&(table.period==period)&(table.comparison==pair)]
                ev=select(event_table).iloc[0]
                a,b=(x[:,:,1]>4).any(1),(y[:,:,1]>4).any(1)
                assert [ev.n,ev.prevented,ev.induced,ev.both,ev.neither]==[len(x),sum(b&~a),sum(a&~b),sum(a&b),sum(~a&~b)]
                if period=='first':
                    f=select(follow).iloc[0]
                    after=(paths[i,mask,4:,1]>4).any(1)
                    assert f.later_event==sum(after&b&~a) and f.clear_through_12==sum(~after&b&~a)
                if len(x):
                    v=[(x[:,:,0]-y[:,:,0]).sum()/len(x)/4,100*(x[:,:,0].sum()/y[:,:,0].sum()-1),
                       15*((x[:,:,1]>4).sum()-(y[:,:,1]>4).sum())/len(x),
                       15*((x[:,:,2]>2).sum()-(y[:,:,2]>2).sum())/len(x),(b.sum()-a.sum())/len(x)]
                    tab=select(effects).set_index('metric')
                    np.testing.assert_allclose(tab.loc[['air','air_percent','nh4_min','do_min','net_prevention'],'mean'],v,atol=1e-8)
    gap=paths[2,:,:4,0]-paths[1,:,:4,0]
    print(w,'included, excluded, high, first 4 delivered flows identical R/S:',
          len(row),excluded,sum(score>=.25),sum(np.all(abs(gap)<1e-6,axis=1)))
    print(w,'all commands, PI recurrences, source traces, paired counts and aggregate points match')
