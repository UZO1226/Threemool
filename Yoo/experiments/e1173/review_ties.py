"""Independent reconstruction of the review's fixed-setting tie frequencies."""
from pathlib import Path
import numpy as np

root=Path("/home/jio/fcsrl_src/results")
groups=[]
for fit in range(113101,113109):
    with np.load(root/f"e1131/dev_{fit}.npz") as n, np.load(root/f"e1132/fit_{fit}.npz") as u:
        ids=[np.flatnonzero((n["arm"]==a)&(n["q"]==q)).item() for a,q in (("F",20),("H",20),("N",25),("N",20))]
        np.testing.assert_array_equal(n["day"],u["dev_raw_days"])
        x=np.concatenate([n["trace"][ids],u["u"][[3]]])
        air,nh,do=np.moveaxis(x,-1,0)
        groups.append(np.stack([air.sum(-1)/4,nh.mean(-1),(nh>4).sum(-1),(do>2).sum(-1)],-1))
data=np.concatenate(groups,axis=1)
for i,j in ((0,1),(2,4),(3,4)):
    d=data[i]-data[j]
    less=d[:,0]<-1e-6
    more=d[:,0]>1e-6
    win=less & (d[:,2:]<=0).all(1)
    loss=more & (d[:,2:]>=0).all(1)
    print(i,j,"n",len(d),"air ties, NH time ties, DO time ties, both ties, eligible success, post win, post loss",
        (1-(less|more).mean()),*(d[:,2:]==0).mean(0),(d[:,2:]==0).all(1).mean(),
        (win|loss).sum()/(less|more).sum(),(win&(d[:,1]<=.05)).mean(),(loss&(d[:,1]>=-.05)).mean())
with np.load(root/"e1173/budget_1.npz") as z:
    print("point settings",z["settings"][0])
    print("F/H bootstrap distinct index pairs",np.unique(z["settings"][1:,0][:,[0,1,3,4]],axis=0,return_counts=True))
with np.load(root/"e1173/budget_1.npz") as z:
    for k in (0,2):
        al,ah,p,bl,bh,q=z["settings"][0,k]
        combos=[(int(a),int(b),w*v) for a,w in ((al,1-p),(ah,p)) for b,v in ((bl,1-q),(bh,q))]
        ties=0.
        for a,b,w in combos:
            blocks=[]
            for fit in range(113101,113109):
                with np.load(root/f"e1131/dev_{fit}.npz") as n,np.load(root/f"e1132/fit_{fit}.npz") as u:
                    x=np.concatenate([n["trace"],u["u"]])[[a,b]]
                    blocks.append((((x[0,:,:,1]>4).sum(1)==(x[1,:,:,1]>4).sum(1)) &
                                   ((x[0,:,:,2]>2).sum(1)==(x[1,:,:,2]>2).sum(1))).mean())
            ties+=w*np.mean(blocks)
        print("actual mixture, joint time ties",k,ties)
