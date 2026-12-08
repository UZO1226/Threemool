from pathlib import Path
import numpy as np
root=Path('/home/jio/fcsrl_src/results')
src=np.load(root/'e1287/inputs.npz')
flow=src['zone'][np.argsort(src['days'])]
counts=[]
gaps=[]
for i in range(3):
    old=np.load(root/f'e1337/fold{i}.npz')
    a=old['air']
    train=flow[1:16+9*i]
    distance=np.maximum(a-train.max((0,1)),train.min((0,1))-a).max((2,3))
    keep=(distance<=1e-9).all(0)
    counts.append(keep.sum())
    paths=old['paths'][:,:,keep]
    minutes=(paths[...,2:].max(-1)>2).sum(-1)*15
    print("within range DO sum by arm and model", minutes.sum(-1).tolist(), "S-T windows differing", (minutes[2]!=minutes[1]).sum(-1).tolist())
    gaps.append(minutes[2]-minutes[1])
    print('fold',i,'within',keep.sum(),'outside at 1e-9', (distance>1e-9).sum(1))
print('pooled eligible windows',sum(counts),'DO share less total (S-T), minutes',np.concatenate(gaps,axis=1).mean(1))
