"""Measure held-date readout from 13 raw observations and archived e174 encoders."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e174"))
import history as h


def samples(root,w,stream):
    features=[];days=[];ids=[];labels={"all":[],"without":[]}
    for shard in range(2):
        with np.load(root/f"e226/{w}/{stream}{shard}.npz") as z:
            o=z["obs"];v=z["values"]
            assert o.shape[-1]==13 and len(o)==6
            gap=v[:,:,:,1]-v[:,:,:,0]
            safe=(gap<=[.05+1e-12,0,0]).all(-1)
            include=z["member"][:,None]!=np.arange(5)
            labels["all"].append(safe.all(-1).reshape(-1))
            labels["without"].append((safe|~include).all(-1).reshape(-1))
            features.append(o.reshape(-1,13));days.append(np.tile(z["day"],len(o)));ids.append(np.tile(z["member"],len(o)))
    return np.concatenate(features),{k:np.concatenate(v) for k,v in labels.items()},np.concatenate(days),np.concatenate(ids)


def representations(x,arm,seed):
    agent=h.factory(arm,seed,h.prep,h.base.common.config(66))
    agent.load(h.OUT/arm/f"seed_{seed}/model_final")
    agent.fixed_encoder.eval()
    with torch.inference_mode():
        return agent.fixed_encoder.zs(agent._t(agent.obs_normalizer(x))).cpu().numpy()


def run(root,w):
    torch.set_num_threads(1)
    h.base.DeviceConfig().select_device(-1)
    out=root/"e226"/w
    ds=[samples(root,w,key) for key in ("fit","base","omit")]
    assert len(set(ds[0][2]))==108 and len(set(ds[1][2]))==34
    assert set(ds[0][2]).isdisjoint(ds[1][2]) and set(ds[1][2])==set(ds[2][2])
    x=np.vstack([d[0] for d in ds])
    cuts=np.cumsum([len(d[0]) for d in ds])[:-1]
    rows=[];pred={}
    for arm,seed in [("time",-1),("raw",-1)]+[(a,s) for s in range(8) for a in ("frozen","full")]:
        if arm=="time":feature=x[:,7:9]
        elif arm=="raw":feature=x
        else:feature=representations(x,arm,seed)
        train,*test=np.split(feature,cuts)
        for label in ("all","without"):
            y=ds[0][1][label]
            for head in ("linear","tree"):
                classifier=(make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000)) if head=="linear" else
                            HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,learning_rate=.1,early_stopping=False,random_state=226))
                if len(np.unique(y))>1:
                    classifier.fit(train.astype(float),y)
                    predictions=[classifier.predict_proba(t.astype(float))[:,1] for t in test]
                else:
                    predictions=[np.full(len(t),float(y[0])) for t in test]
                for i,stream in enumerate(("base","omit")):
                    target=ds[i+1][1][label]
                    p=predictions[i]
                    can_score=len(np.unique(y))==2 and len(np.unique(target))==2
                    rows.append(dict(world=w,arm=arm,seed=seed,label=label,head=head,stream=stream,
                                     auc=roc_auc_score(target,p) if can_score else np.nan,
                                     ap=average_precision_score(target,p) if target.any() else np.nan,
                                     train_pos=y.sum(),train_n=len(y),pos=target.sum(),n=len(target)))
                    pred[f"{arm}_{seed}_{label}_{head}_{stream}"]=p
        print(w,arm,seed,flush=True)
    pd.DataFrame(rows).to_csv(out/"readout.csv",index=False)
    np.savez_compressed(out/"predictions.npz",**pred)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("world")
    a=p.parse_args();run(a.root,a.world)
