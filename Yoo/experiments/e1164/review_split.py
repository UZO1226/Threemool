"""Aggregate thinning strata and compare cost per cut using paired day-block weights."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1160"))
from transfer import ROOT,stats


def main():
    panel,original,cap=[],[],[]
    sizes=np.array([i.bit_count() for i in range(64)])
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1164/fit_{fit}.npz") as z:
            days=z["day"]
            panel.append(z["panel"].reshape(2,9,27,5,4))
            original.append(sizes[z["original"][:,0]].reshape(2,27,5))
            cap.append(sizes[z["cap"]].reshape(2,3,27,5))
    p=np.array(panel)
    n=np.array(original)
    weights=stats.weights(days)
    # pool episode sums within each resampled day; subsets have unequal sizes by date
    def sample(x):
        return weights @ x.mean(axis=(0,2))
    output=[]
    def row(name,key,vec):
        output.append([name,key,*stats.summary(vec)])
    for grp,mask in [("equal",n[:,0]==n[:,1]),("clock_thinned",n[:,0]<n[:,1]),("recorded_thinned",n[:,0]>n[:,1])]:
        frac=sample(mask)
        row(grp,"fraction",frac)
        row(grp,"nh4",sample(mask*(p[:,1,8,:,:,1]-p[:,1,7,:,:,1]))/frac)
        row(grp,"air_pct",-100*sample(mask*(p[:,1,8,:,:,0]-p[:,1,7,:,:,0]))/sample(mask*p[:,1,0,:,:,0]))
    cap=np.array(cap)
    for w,world in enumerate(("recorded","clock")):
        vals=[]
        for a,arm in enumerate(("F","H","N")):
            idx=2*(a+1)
            freq=sample(cap[:,w,a])
            nh=sample(p[:,w,idx,:,:,1]-p[:,w,0,:,:,1])
            air=-100*sample(p[:,w,idx,:,:,0]-p[:,w,0,:,:,0])/sample(p[:,w,0,:,:,0])
            row(world+"_"+arm,"count",freq)
            vals.append(dict(count=freq,nh4=nh,air_pct=air,nh_per_cut=nh/freq,nh_per_air=nh/air))
        for other,tag in zip(vals[1:],["H","N"]):
            for metric,value in vals[0].items():
                row(world+"_F_minus_"+tag,metric,value-other[metric])
    pd.DataFrame(output,columns=["group","metric","point","lo","hi","draws"]).to_csv(HERE/"review_split.csv",index=False)

if __name__=="__main__":
    main()
