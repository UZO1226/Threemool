"""Forecast the signed one-hour error of a frozen wastewater process model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e30"))
from darrow_env import Dynamics, EXO, STATE, ZONES

ROOT = Path("/home/jio/fcsrl_src/results")
PREP = ROOT / "e139/main"
RAW = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")
OUT = ROOT / "e165/main"


def checked(n, name):
    folder = PREP / f"prefix{n}/prepared"
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder/name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["hashes"][name]
    assert len(manifest["train"]) == n
    return path


def inputs():
    source = pd.read_pickle(checked(148, "data.pkl"))
    frame = source["data"]
    assert len(frame) == 188*96 and str(frame.index[-1].date()) == "2021-11-09"
    assert frame.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    online = RAW / "train_val_test_online_dataset.csv"
    origin = pd.Timestamp(pd.read_csv(online, sep="\t", nrows=1).DATETIME.iloc[0])
    delta = (frame.index - origin) / pd.Timedelta(days=1)
    offset = int(round(delta[0] * 96))
    rows = pd.read_csv(online, sep="\t", nrows=offset+len(frame), parse_dates=["DATETIME"]).iloc[offset:]
    assert pd.DatetimeIndex(rows.DATETIME).equals(frame.index)
    np.testing.assert_allclose(frame[STATE+ZONES],
                               rows[["NH4","NO3","DO_1","DO_2","DO_3"]+[f"Q_air_{k}" for k in range(1,6)]])
    # Read only the fixed prefix of the dynamic influent stream needed for last-observation carry forward.
    import csv
    samples = []
    with (RAW/"train_val_test_dynamic_influent.csv").open() as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        next(reader)
        for row in reader:
            if float(row["Time"]) > delta[-1]:
                break
            samples.append([float(row[k]) for k in ["Time","S_NH","S_ND","X_ND","S_S","X_S"]])
    samples = np.array(samples)
    assert np.all(np.diff(samples[:,0])>0)
    left = np.searchsorted(samples[:,0],delta,side="right")-1
    assert (left>=0).all() and np.all(samples[left,0]<=delta)
    exo = frame[EXO].to_numpy(copy=True)
    exo[:,4:] = samples[left,1:]
    return frame, exo


def paths(dyn, s, exo, z, i, replay):
    members = []
    for m in range(5):
        current = s[i].copy()
        prev = z[i-1]
        steps = []
        for h in range(4):
            j = i+h if replay else i
            current = dyn.step(current, exo[j], z[j], prev, np.full(len(i),m))
            steps.append(current)
            prev = z[j]
        members.append(np.stack(steps,axis=1))
    return np.stack(members,axis=1)


def disc_x(state, q, temp, air, nxt):
    delta = nxt-state
    return np.column_stack([state, q, temp, air, delta, abs(delta)])


def make_rows(check):
    frame, exo = inputs()
    s = frame[STATE].to_numpy(float)
    z = frame[ZONES].to_numpy(float)
    air = z.sum(axis=1)
    dyn = Dynamics(checked(108, "surrogate.pkl"))
    i = np.arange(len(frame))
    i = i[(i>=108*96) & (i%96>=4) & (i%96<92) & (s[:,0]<=4)]
    if check:
        i = i[i//96 < 110][:80]
    held = paths(dyn,s,exo,z,i,False)
    replay = paths(dyn,s,exo,z,i,True)
    np.testing.assert_array_equal(held[:,:,0], replay[:,:,0])
    truth = s[i[:,None]+np.arange(1,5),0]
    day = i//96 - 108
    if check:
        extra = exo.copy()
        altz = z.copy()
        j = i[:1]
        extra[j[0]+1:j[0]+4] += 10
        altz[j[0]+1:j[0]+4] += 100
        np.testing.assert_array_equal(paths(dyn,s,extra,altz,j,False),held[:1])
        for m in range(5):
            x = np.column_stack([s[j],exo[j],z[j]/1000,z[j-1]/1000])
            val = np.clip(s[j,0]+dyn.models[m][0].predict(x),0,dyn.hi[0])
            np.testing.assert_allclose(held[0,m,0,0],val[0])
        print("Passed origin-only replay invariance, native one-step, source and time checks.")
        return
    actual = disc_x(s[i], exo[i,0], exo[i,1], air[i],s[i+1])
    simulated = np.stack([disc_x(s[i],exo[i,0],exo[i,1],air[i],held[:,m,0]) for m in range(5)],axis=1)
    fit = day<20
    # Each state and action receives equal real and simulated total weight.
    a, b = actual[fit], simulated[fit]
    x = np.concatenate([a,b.reshape(-1,b.shape[-1])])
    lab = np.repeat([1,0],[len(a),5*len(a)])
    w = np.where(lab==1,1.,.2)
    scaler = StandardScaler().fit(x,sample_weight=w)
    clf = LogisticRegression(C=1,max_iter=500).fit(scaler.transform(x),lab,sample_weight=w)
    odds = clf.decision_function(scaler.transform(simulated.reshape(-1,b.shape[-1]))).reshape(-1,5)
    assert np.isfinite(odds).all()
    end = held[:,:,-1,0]
    means = replay[:,:,:,0].mean(axis=1)
    return pd.DataFrame(dict(time=frame.index[i],day=day,nh4=s[i,0],d15=s[i,0]-s[i-1,0],
                             d60=s[i,0]-s[i-4,0],mean=end.mean(axis=1),spread=end.std(axis=1),
                             log_odds=odds.mean(axis=1),no3=s[i,1],do1=s[i,2],do2=s[i,3],do3=s[i,4],
                             inflow=exo[i,0],temp=exo[i,1],air=air[i],air_change=air[i]-air[i-1],
                             sin=exo[i,2],cos=exo[i,3],target=truth[:,-1]-means[:,-1],
                             observed_end=truth[:,-1],replay_end=means[:,-1],held_end=end.mean(axis=1),
                             actual_event=truth.max(axis=1)>4,replay_event=means.max(axis=1)>4))


def metrics(truth, pred):
    ranks = rankdata(np.column_stack([truth,pred]),axis=0)
    return np.corrcoef(ranks.T)[0,1:], np.abs(truth[:,None]-pred).mean(axis=0)


def score(d):
    prior=d[(d.day>=20)&(d.day<40)]
    ev=d[d.day>=40].copy()
    core=['nh4','d15','spread','log_odds','mean']
    arms=dict(slope=core[:2],spread_only=['spread'],discriminator=['log_odds'],combined=core,
              process=core+['d60','no3','do1','do2','do3','inflow','temp','air','air_change','sin','cos'])
    for name, cols in arms.items():
        reg=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(prior[cols],prior.target)
        ev[name]=reg.predict(ev[cols])
    names=list(arms)
    truth=ev.target.to_numpy()
    pred=ev[names].to_numpy()
    rho,mae=metrics(truth,pred)
    constant=prior.target.median()
    stat=[dict(method=k,spearman=r,mae=m) for k,r,m in zip(names,rho,mae)]
    stat.extend(dict(method=k,spearman=np.nan,mae=np.abs(truth-v).mean()) for k,v in [('zero',0),('constant',constant)])
    groups=[np.flatnonzero(ev.day.to_numpy()==day) for day in range(40,80)]
    assert all(len(g)>0 for g in groups)
    draws=np.random.default_rng(0).integers(40,size=(2000,8,1))
    samples=[]
    for blocks in ((draws+np.arange(5))%40).reshape(-1,40):
        ix=np.concatenate([groups[j] for j in blocks])
        r,m=metrics(truth[ix],pred[ix])
        samples.append(np.r_[r[-1]-r[:-1],m[-1]-m[names.index('combined')],
                              m[-1]-np.abs(truth[ix]-constant).mean()])
    lo, hi=np.quantile(samples,[.025,.975],axis=0)
    comps=['rho_process_minus_'+n for n in names[:-1]]+['mae_process_minus_combined','mae_process_minus_constant']
    diff=np.r_[rho[-1]-rho[:-1],mae[-1]-mae[-2],mae[-1]-stat[-1]['mae']]
    ci=pd.DataFrame(dict(comparison=comps,value=diff,low=lo,high=hi))
    events=[]
    for name,p in [('discriminator_fit',d[d.day<20]),('regression_fit',prior),('evaluation',ev)]:
        a,b=p.actual_event,p.replay_event
        events.append(dict(period=name,n=len(p),tp=(a&b).sum(),fp=(~a&b).sum(),fn=(a&~b).sum(),tn=(~a&~b).sum()))
    OUT.mkdir(parents=True,exist_ok=True)
    d.to_csv(OUT/'windows.csv',index=False)
    ev.to_csv(OUT/'predictions.csv',index=False)
    for name,tab in [('metrics',pd.DataFrame(stat)),('intervals',ci),('events',pd.DataFrame(events))]:
        tab.to_csv(OUT/(name+'.csv'),index=False)
        print(tab.round(4).to_string(index=False))
    print('spread vs absolute error',spearmanr(ev.spread,abs(truth)).statistic)
    print('constant',constant)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['check','run'])
    task=p.parse_args().task
    d=make_rows(task=='check')
    if task=='run':
        score(d)
