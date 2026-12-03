"""Follow an isolated guarded pulse by ordinary FCSRL and measure its payback."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e572 import grouped

control=grouped.authority
PROJECT="e579_isolated_pulse_horizons"
HORIZONS=(1,4,12,120)


class Menu:
    def __init__(self, paths, actions, info):
        self.paths,self.actions,self.info=paths,actions,info
        self.rows=np.flatnonzero(info[4]["neighbors"]>0)
        self.start=15+6*((info[2][self.rows]-1)//3)
        self.parent=info[4]["parent"][self.rows]
        a,h,o=np.moveaxis(paths,-1,0)
        values=np.stack((.25*a,15*(h>4),15*(o>2),h),axis=-1)
        zero=np.zeros((*values.shape[:2],1,4))
        self.integral=np.concatenate([zero,values.cumsum(2)],axis=2)

    def flows(self,j,prefix):
        return self.actions[(1<<j)-1+prefix,self.rows][:,[0,1,4]].T

    def pair(self,j,prefix):
        lo,hi,base=self.flows(j,prefix)
        assert ((lo==base)|(hi==base)).all()
        basic=(hi==base)&(hi!=lo)
        masks=[]
        step=self.start+j-1
        for bit in (basic,~basic):
            current=prefix+(bit.astype(int)<<j)
            for k in range(j+1,4):
                low,high,b=self.flows(k,current)
                assert ((low==b)|(high==b)).all()
                current=current+(((low!=b).astype(int))<<k)
                np.testing.assert_array_equal(self.paths[current,self.rows,self.start+k-1,0],b)
            masks.append(current)
        base_mask,other_mask=masks
        np.testing.assert_array_equal(self.paths[base_mask,self.rows,step,0],base)
        np.testing.assert_array_equal(self.paths[other_mask,self.rows,step,0],np.where(basic,lo,hi))
        feasible=(lo!=hi)&(control.NEXT[j,self.parent,prefix,0]!=control.NEXT[j,self.parent,prefix,1])
        return step,base_mask,other_mask,basic,feasible

    def delta(self,step,base,other,h):
        end=np.minimum(120,step+h)
        def costs(m):
            return self.integral[m,self.rows,end]-self.integral[m,self.rows,step]
        out=costs(other)-costs(base)
        out[:,3]/=(end-step)
        return out

    def preferred(self,j,prefix):
        s=self.info[4]
        if j==1:
            return (s["at45"][self.rows]>>1)&1
        t=self.start+j-1
        now=self.paths[prefix,self.rows,t-1]
        old=self.paths[prefix,self.rows,t-2]
        h,o=now[:,1:].astype(np.float32).astype(float).T
        h0,o0=old[:,1:].astype(np.float32).astype(float).T
        rule=s["rule60" if j==2 else "rule75"][self.rows]
        signal=np.choose(np.clip(rule-2,0,2),(h-h0,o0-o,old[:,0]-now[:,0]))
        return np.where(rule<2,rule,np.where(signal==0,(self.parent>>j)&1,signal>0)).astype(int)


def accepts(delta):
    return (delta[:,0]<-1e-9)&(delta[:,1:]<=np.array([0.,0.,.05])+1e-9).all(1)


def run(root,seed,pilot):
    records,metrics,masks=[],[],[]
    folder=f"s{seed}"
    for stage in ("fit","check"):
        for world in control.dose.pi.WORLDS:
            info=control.dose.program(root,folder,stage,world)
            days,member,_,_,s,original,ref=info
            _,_,_,paths,neutral,_=grouped.load_run(root,seed,stage,world)
            with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
                menu=Menu(paths,f["actions"],info)
            r=menu.rows
            for h in (0,*HORIZONS):
                prefix=s["at45"][r]%2
                for j in (1,2,3):
                    default=menu.preferred(j,prefix)
                    step,base,other,basic,feasible=menu.pair(j,prefix)
                    if h==0:
                        for horizon in HORIZONS:
                            values=menu.delta(step,base,other,horizon)
                            for i in np.flatnonzero(feasible):
                                q=r[i]
                                records.append(dict(seed=seed,stage=stage,world=world,day=days[q],member=member[q],
                                                    slot=j,h=horizon,base_mask=base[i],pulse_mask=other[i],
                                                    **dict(zip(("air","nh","do","mean_nh"),values[i]))))
                    else:
                        use=accepts(menu.delta(step,base,other,h))
                        low,high,_=menu.flows(j,prefix)
                        default=np.where(low!=high,np.where(use,~basic,basic),default)
                    prefix=control.NEXT[j,menu.parent,prefix,default.astype(int)]
                final=original.copy()
                final[r]=prefix
                trace=paths[final,np.arange(len(days))]
                if h==0:
                    np.testing.assert_array_equal(trace,ref)
                metrics.extend(control.budget.measures(trace,neutral,dict(seed=seed,stage=stage,world=world,h=h)))
                masks.extend(dict(seed=seed,stage=stage,world=world,h=h,day=d,member=m,mask=k)
                             for d,m,k in zip(days,member,final))
            print(seed,stage,world,"reference and baseline continuations checked",flush=True)
            if pilot:
                return
    dest=root/PROJECT/folder
    dest.mkdir(parents=True,exist_ok=True)
    for name,table in (("pairs",records),("metrics",metrics),("masks",masks)):
        pd.DataFrame(table).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","pairs","masks"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
