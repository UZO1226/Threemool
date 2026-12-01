"""Run the frozen selector after the two archived e190 commands."""
import argparse
import copy
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e144"))
import choices


def run(out,prefix,seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env,_,episodes,policy,air,states=choices.load(prefix,seed)
    raw=pd.read_csv(out.parent/"e190"/f"p{prefix}_s{seed}.csv.gz",float_precision="round_trip")
    raw=raw[(raw.split=="dev") & (raw.step+12<=95)].copy()
    days=sorted({d for d,_ in episodes})
    lanes={d:episodes.index((d,i%5)) for i,d in enumerate(days)}
    records=[]
    for t,g in raw.groupby("step"):
        src=np.array([lanes[d] for d in g.day])
        parents=np.repeat(src,10)
        fork=copy.copy(env)
        fork.member=np.tile(np.arange(5),len(parents)//5)
        fork.t=0
        fork.state=states[parents,t-1].copy()
        fork.prev_air=air[parents,t-1].copy()
        fork.prev_zone=fork.prev_air[:,None]*env.x["frac"][parents,t-1]
        fork.x={k:env.x[k][parents,t:t+13] for k in ("exo","frac")}
        a=np.repeat(g[["low","high"]].to_numpy().ravel(),5)
        nh=np.zeros(len(a),int)
        for step in range(1,13):
            obs,_,_,_,info=fork.step(a)
            nh+=info["v_nh4"].astype(int)
            if step in (4,12):
                counts=nh.reshape(len(g),2,5)
                for j,end in enumerate(("low","high")):
                    if step==4:
                        np.testing.assert_array_equal(counts[:,j],g[[f"{end}_nh{i}" for i in range(5)]])
                    for m in range(5):
                        g=g.assign(**{f"{end}_{step}_{m}":counts[:,j,m]})
            if step<12:
                a=policy.act_det(obs)[:,0]
        records.append(g[["day","step"]+[c for c in g if c.startswith(("high_4_","low_4_","high_12_","low_12_"))]])
    pd.concat(records).to_csv(out/f"h{prefix}_{seed}.csv.gz",index=False,mode="x")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("prefix",type=int)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    run(a.out,a.prefix,a.seed)
