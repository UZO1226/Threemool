"""Evaluate sensitivity to weighting and a singleton date without refitting."""
import joblib
import numpy as np
import pandas as pd
import torch
from recovery import HERE, OUT, Features, old, samples

def run():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    x,frame=samples()
    train=frame.period=='early'
    y=frame.loc[train,'recovered'].to_numpy()
    test=pd.read_csv(OUT/'predictions.csv')
    models=joblib.load(OUT/'models.joblib')
    single=test.day=='2021-11-06'
    assert single.sum()==1 and test.loc[single,'recovered'].item()==1
    rows=[]
    for name in ['frequency','trend','raw']+[f'{a}_{s}' for s in range(8) for a in ['fixed','learned']]:
        if name=='frequency':
            p=np.full(len(y),y.mean())
        else:
            arm,_,seed=name.partition('_')
            feature=x[:,[0,11,12]] if arm=='trend' else Features(int(seed or 0)).get(x,arm)
            p=models[name].predict_proba(feature[train])[:,1]
        err=(test[name]-test.recovered)**2
        rows.append([name,np.mean((p-y)**2),np.mean((p>=.5)==y),test.loc[single,name].item(),
                     err.groupby(test.day).mean().mean(),err[~single].groupby(test.loc[~single,'day']).mean().mean(),err.mean()])
    table=pd.DataFrame(rows,columns='method fit_brier fit_accuracy singleton day_score three_days window_score'.split()).set_index('method')
    table.to_csv(HERE/'review_support.csv')
    print(table.round(5).to_string())
    for name in ['fixed','learned']:
        print(name,table.loc[[f'{name}_{i}' for i in range(8)]].mean().round(5).to_dict())
    print('passes on three days',sum(table.loc[f'learned_{i}','three_days']<table.loc[['raw','trend',f'fixed_{i}'],'three_days'].min() for i in range(8)))
if __name__=='__main__':
    run()
