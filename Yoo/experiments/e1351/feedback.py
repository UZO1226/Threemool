"""Compare output-only and recurrent DO3 corrections in a frozen replay."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
MODES = ('N','O','S','R')
QUALITY = ('max_mae','do3_mae','nh4_mae','mismatch_minutes')
OUTCOMES = ('do_minutes','nh4_minutes','terminal_nh4','volume')


def correct(raw, bias, upper):
    value = raw + bias
    return value.clip(0, upper), (value < 0) | (value > upper)


def smoke():
    value, clipped = correct(np.array([0.1,2.,1.]),np.array([-.2,.5,.25]),2.)
    np.testing.assert_equal(value,[0,2,1.25])
    np.testing.assert_equal(clipped,[True,True,False])


def simulate(st, prev, air, exo, bank, upper, bias, mode):
    paths, clipping = [], []
    for h, current in enumerate(air.transpose(1,0,2)):
        x = np.column_stack((st,exo[:,h],current/1000,prev/1000))
        raw = np.clip(st + np.column_stack([m.predict(x) for m in bank]),0,upper)
        visible = raw.copy()
        clipped = np.zeros(len(st),dtype=bool)
        if mode in ('R','O') or (mode=='S' and h==0):
            visible[:,4], clipped = correct(raw[:,4],bias,upper[4])
        paths.append(visible)
        clipping.append(clipped)
        st = raw if mode=='O' else visible
        prev = current
    return np.stack(paths,1), np.stack(clipping,1)


def summarize(pred, observed, volume):
    top = pred[...,2:].max(-1)
    actual = observed[...,2:].max(-1)
    nh = pred[...,0]
    return np.column_stack((abs(top-actual).mean(1),abs(pred[...,4]-observed[...,4]).mean(1),
                            abs(nh-observed[...,0]).mean(1),((top>2)!=(actual>2)).sum(1)*15,
                            (top>2).sum(1)*15,(nh>4).sum(1)*15,nh[:,-1],volume))


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as raw:
        order = raw['days'].argsort()
        days,state,flow,exo = [raw[k][order] for k in ('days','state','zone','exo')]
    rows = []
    for f in range(3):
        with np.load(ROOT/f'e1347/fold{f}.npz') as old:
            dates,u = old['dates'],old['u']
            air,archived = old['air'][[4,0]],old['paths'][[4,0]]
        with np.load(ROOT/f'e1350/fold{f}.npz') as hist:
            np.testing.assert_equal(dates,hist['dates'].repeat(20))
            bias = hist['offsets'][:,1,0,0].repeat(20)
        d = days.searchsorted(dates)
        t = u[:,None]+np.arange(1,9)
        obs = state[d[:,None],t+1]
        initial = state[d,u+1]
        bank,upper = joblib.load(ROOT/f'e1322/models{f}.joblib')
        saved,clipped = [],[]
        for name,commands,ref in zip(('L','F'),air,archived):
            policy_paths,policy_clips = [],[]
            for mode in MODES:
                p,c = simulate(initial,flow[d,u],commands,exo[d[:,None],t],
                               bank[1],upper,bias,mode)
                if mode=='N':
                    np.testing.assert_equal(p,ref)
                policy_paths.append(p)
                policy_clips.append(c)
                vals = summarize(p,obs,commands.sum((1,2))/4)
                for date in np.unique(dates):
                    row = vals[dates==date].mean(0)
                    if name=='F':
                        row[:len(QUALITY)] = np.nan
                    rows.append((f,date,name+mode,*row))
            saved.append(policy_paths)
            clipped.append(policy_clips)
        vals = summarize(initial[:,None].repeat(8,axis=1),obs,np.zeros(len(u)))
        for date in np.unique(dates):
            row=vals[dates==date].mean(0)
            row[len(QUALITY):]=np.nan
            rows.append((f,date,'K',*row))
        np.savez_compressed(out/f'fold{f}.npz',dates=dates,u=u,bias=bias,paths=saved,
                            clipped=clipped,policies=('L','F'),modes=MODES)
    daily=pd.DataFrame(rows,columns=['fold','date','arm',*QUALITY,*OUTCOMES])
    daily.to_csv(out/'daily.csv',index=False)
    starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows=[]
    for metric in QUALITY+OUTCOMES:
        g=daily.pivot(index=['fold','date'],columns='arm',values=metric)
        if metric in QUALITY:
            terms={a+'-'+b:g[a]-g[b] for a,b in [('LR','LO'),('LR','K'),('LR','LS'),('LO','LN')]}
        else:
            terms={'F'+m+'-L'+m:g['F'+m]-g['L'+m] for m in MODES}
            terms['R-N_effect']=terms['FR-LR']-terms['FN-LN']
        for name,v in terms.items():
            diff=v.to_numpy()
            rows.append((metric,name,diff.mean(),*np.quantile(diff[idx].mean(1),[.025,.975])))
    table=pd.DataFrame(rows,columns='metric contrast mean lo hi'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1351')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
