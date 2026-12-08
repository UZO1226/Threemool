"""Replay a one-interval zone-five airflow reduction after observed DO3 rises."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
ARMS = ('L', 'H', 'G', 'U')
METRICS = ('volume','nh_minutes','do_minutes','terminal_nh')


def commands(prior, logged, change, threshold):
    hold = np.repeat(prior[:,None], 4, axis=1)
    gate = change > threshold
    pulse = hold.copy()
    pulse[gate,0,4] *= .9
    base = prior[:,4].sum()
    ratio = .1*prior[gate,4].sum()/base if base else 0.
    uniform = hold.copy()
    uniform[:,0,4] *= 1-ratio
    np.testing.assert_allclose(uniform.sum(axis=(0,1)),pulse.sum(axis=(0,1)))
    return np.stack((logged,hold,pulse,uniform)), gate, ratio


def smoke():
    q = np.ones((4,5))*100
    def make(q):
        return commands(q, np.repeat(q[:,None],4,1),np.array([-.2,.1,.2,.3]),.1)
    air, gate, ratio = make(q)
    np.testing.assert_equal(gate,[False,False,True,True])
    np.testing.assert_allclose(air[2,:,0,4],[100,100,90,90])
    np.testing.assert_allclose(air[3,:,0,4],95)
    assert ratio == .05
    q[:,4]=0
    air,_,ratio=make(q)
    assert ratio==0
    np.testing.assert_equal(air[1],air[2])


def simulate(initial, previous, exo, schedules, bank, upper, masked):
    # Each model sees the same four schedules and its own predicted state.
    n = len(initial)
    cur = np.tile(initial,(len(schedules),1))
    prev = np.tile(previous,(len(schedules),1))
    steps = []
    for h in range(4):
        air = schedules[:,:,h].reshape(-1,5)
        x = np.column_stack((cur,np.tile(exo[:,h],(len(schedules),1)),air/1000,prev/1000))
        inc = [m.predict(x) for m in bank[:4]]
        if masked is None:
            inc.append(bank[4].predict(x))
        else:
            x[:,4] = 0.
            inc.append(masked.predict(x))
        cur = np.clip(cur+np.stack(inc,axis=1),0,upper)
        steps.append(cur.reshape(len(schedules),n,5))
        prev = air
    return np.stack(steps,axis=2)


def run(out):
    out.mkdir(exist_ok=False)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    days,s,e,q = [raw[k][order] for k in ('days','state','exo','zone')]
    archive = pd.read_csv(ROOT/'e1354/transitions.csv',float_precision='round_trip')
    rows=[]; counts=[]
    for f in range(3):
        bank,cap = joblib.load(ROOT/f'e1322/models{f}.joblib')
        masked = joblib.load(ROOT/f'e1352/model{f}.joblib')
        times = np.arange(8,92)
        ix = times[:,None]+np.arange(4)
        dates=[]; paths=[]; flows=[]; gates=[]; thresholds=[]; ratios=[]
        for day in range(18+9*f,27+9*f):
            date=days[day]
            hist = np.diff(s[day-2:day,7:92,4],axis=1)
            cut = np.quantile(abs(hist),.95)
            change = s[day,times,4]-s[day,times-1,4]
            old = archive[archive.date==date].sort_values('t')
            np.testing.assert_equal(old.t.values,times)
            np.testing.assert_equal(old.P.values,change)
            np.testing.assert_allclose(old.threshold_P.values,cut,atol=1e-14)
            prior = q[day,times-1]
            schedules,gate,ratio = commands(prior,q[day,ix],change,cut)
            water = np.stack([simulate(s[day,times],prior,e[day,ix],schedules,bank[1],cap,m)
                              for m in (None,masked)])
            dates.append(date); paths.append(water); flows.append(schedules)
            gates.append(gate); thresholds.append(cut); ratios.append(ratio)
            volume = schedules.sum((2,3))/4
            for j,model in enumerate(('N','M')):
                for i,arm in enumerate(ARMS):
                    p = water[j,i]
                    nh = p[...,0]; high_do=p[...,2:].max(-1)>2
                    rows.append((f,date,model,arm,volume[i].mean(),(nh>4).sum(1).mean()*15,
                                 high_do.sum(1).mean()*15,nh[:,-1].mean()))
                first = water[j,2,:,0]-water[j,1,:,0]
                counts.append((f,date,model,gate.sum(),(gate & (prior[:,4]>0)).sum(),
                               first[gate,4].sum(),first[gate,0].sum(),
                               (first[gate,4]!=0).sum(),(first[gate,0]!=0).sum()))
        np.savez_compressed(out/f'fold{f}.npz',dates=dates,t=times,air=flows,paths=paths,
                            gates=gates,thresholds=thresholds,ratio=ratios,arms=ARMS,models=['N','M'])
    df=pd.DataFrame(rows,columns=['fold','date','model','arm',*METRICS])
    df.to_csv(out/'daily.csv',index=False)
    pd.DataFrame(counts,columns='fold date model gates effective do3_diff_sum nh_diff_sum do3_changed nh_changed'.split()).to_csv(out/'gates.csv',index=False)
    starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows=[]
    for model,part in df.groupby('model'):
        for metric in METRICS:
            wide=part.pivot(index=['fold','date'],columns='arm',values=metric)
            terms={'G-L':wide.G-wide.L,'G-H':wide.G-wide.H,'G-U':wide.G-wide.U,'H-L':wide.H-wide.L}
            if metric=='volume': terms['G-0.99L']=wide.G-.99*wide.L
            for name,v in terms.items():
                val=v.to_numpy()
                rows.append((model,metric,name,val.mean(),*np.quantile(val[idx].mean(1),[.025,.975])))
    tab=pd.DataFrame(rows,columns='model metric contrast mean lo hi'.split())
    tab.to_csv(out/'intervals.csv',index=False)
    print(tab.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1355')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
