"""Threshold each simulated member before pooling over analogs and dynamics."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1281'))
from score import events,samples

out = Path(os.environ.get('E1282_OUT','/home/jio/fcsrl_src/results/e1282'))


def main():
    with np.load(out/'records.npz') as z:
        days,blocks = z['days'],z['blocks']
        target = z['target']
        labels = events(target)
        paths = z['paths']
        prob = {a:events(p).mean((1,2)) for a,p in zip(['A','C'],paths)}
        prob.update(P=events(z['p_path']).mean(1),R=z['history_freq'],
                    H=np.broadcast_to(events(z['initial'])[:,None],labels.shape).astype(float),
                    Z=np.zeros_like(labels,dtype=float))
        truth = z['actual_flow']
        flows = list(z['schedules'].mean(axis=2))+[z['previous'][:,None]]
        errors = [np.abs(flow-truth).mean((0,1)) for flow in flows]
        sensors = {a:(p[...,2:]>2).mean((1,2)) for a,p in zip(['A','C'],paths)}
        sensors['P'] = (z['p_path'][...,2:]>2).mean(1)
    brier,stats,daily,contrasts,sensor_table = {},[],[],[],[]
    for a,p in prob.items():
        brier[a] = ((p-labels)**2).reshape(len(days),6,12,2).mean((1,2))
        for k,name in enumerate(['NH4','DO']):
            alarm = p[...,k]>=.5
            obs = labels[...,k]
            hits = (alarm&obs).sum()
            stats.append(dict(arm=a,endpoint=name,brier=brier[a][:,k].mean(),actual=obs.sum(),
                              alarms=alarm.sum(),hits=hits,precision=hits/alarm.sum() if alarm.any() else np.nan,
                              recall=hits/obs.sum()))
            for d,score in zip(days,brier[a][:,k]):
                daily.append(dict(date=d,arm=a,endpoint=name,brier=score))
    for a,p in sensors.items():
        for j in range(3):
            alarm,obs = p[...,j]>=.5,target[...,j+2]>2
            sensor_table.append(dict(arm=a,sensor=j+1,alarms=alarm.sum(),hits=(obs&alarm).sum(),actual=obs.sum()))
    draws = samples(days,blocks)
    gate = {}
    for ref in ('P','C','Z','R','H'):
        for k,name in enumerate(['NH4','DO']):
            v = brier['A'][:,k]-brier[ref][:,k]
            row = dict(reference=ref,endpoint=name,mean=v.mean())
            for method,idx in draws.items():
                row[method+'_low'],row[method+'_high'] = np.quantile(v[idx].mean(1),[.025,.975])
            if name=='DO' and ref!='H':
                gate[ref] = bool(row['stratified_high']<0)
            contrasts.append(row)
    airflow = pd.DataFrame(errors,index=['A','C','P'],columns=['zone'+str(i+1) for i in range(5)])
    airflow.to_csv(out/'flow_mae.csv',mode='x',index_label='arm')
    for name,table in [('scores',stats),('sensors',sensor_table),('daily',daily),('effects',contrasts)]:
        pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False,mode='x')
    with (out/'gate.json').open('x') as f:
        json.dump(gate,f,indent=2)


if __name__=='__main__':
    main()
