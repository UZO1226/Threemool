"""Execute three feedback rules for accepting or declining available physical corrections."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e569 import cross

dose,budget,bounds=cross.dose,cross.budget,cross.bounds
PROJECT="e570_accept_decline"
PROGRAMS=list(product(range(3),repeat=3))
# All four-bit schedules stay within the original two edits and three high commands.
NEXT=np.zeros((4,16,16,2),int)
for slot in (1,2,3):
    for parent,prefix,target in product(range(15),range(1<<slot),range(2)):
        if any(m.bit_count()<=3 and (m^parent).bit_count()<=2 and m%(1<<slot)==prefix for m in range(16)):
            NEXT[slot,parent,prefix,target]=dose.allowed_action(target,(),parent,prefix,slot)


def next_prefix(slot,parent,prefix,default,mode,lo,hi,base):
    desired=default.copy()
    varying=hi!=lo
    assert ((base==lo)|(base==hi)).all()
    if mode==1:
        desired[varying]=(base[varying]==lo[varying])
    elif mode==2:
        desired[varying]=(base[varying]==hi[varying])
    return NEXT[slot,parent,prefix,desired.astype(int)]


def route(paths,actions,rows,start,ctx,program):
    parent,first,r60,r75=ctx
    prefix=first%2
    for j,mode in enumerate(program,1):
        node=(1<<j)-1+prefix
        lo,hi,base=actions[node,rows][:,[0,1,4]].T
        if j==1:
            preferred=(first>>1)&1
        else:
            t=start+j-1
            now=paths[prefix,rows,t-1]
            previous=paths[prefix,rows,t-2]
            h,o=now[:,1:].astype(np.float32).astype(float).T
            h0,o0=previous[:,1:].astype(np.float32).astype(float).T
            rule=r60 if j==2 else r75
            signal=np.choose(np.clip(rule-2,0,2),(h-h0,o0-o,previous[:,0]-now[:,0]))
            preferred=np.where(rule<2,rule,np.where(signal==0,(parent>>j)&1,signal>0))
        prefix=next_prefix(j,parent,prefix,preferred,mode,lo,hi,base)
        delivered=np.where(prefix&(1<<j),hi,lo)
        np.testing.assert_array_equal(paths[prefix,rows,start+j-1,0],delivered)
    return prefix


def live(study,stage,world,info,program,*,after_command=None,select_bit=None):
    days,members,code,initial,state,_,_=info
    start=np.where(code,12+6*((code-1)//3),120)
    support=state["neighbors"]>0
    picks=initial.copy()
    programs=np.broadcast_to(np.asarray(program), (len(code),3))
    def switch(t,obs,history,base,goal,candidate,accepted):
        for j in (1,2,3):
            rows=np.flatnonzero(support&(t==start+2+j))
            if not len(rows):
                continue
            if select_bit is not None:
                bits=select_bit(t,j,rows,picks.copy(),obs,base,candidate,accepted)
                for r,bit in zip(rows,bits,strict=True):
                    prefix=int(picks[r])%(1<<j)
                    picks[r]=dose.allowed_action(int(bit),(),int(state["parent"][r]),prefix,j)
                    assert picks[r]>>j==int(bit)
                continue
            for r in rows:
                mode=programs[r,j-1]
                prefix=int(picks[r])%(1<<j)
                parent=int(state["parent"][r])
                if j==1:
                    desired=(int(state["at45"][r])>>1)&1
                else:
                    now=dose.policies.fb.water(obs[r:r+1]).astype(float)[0]
                    old=history[-2][r,1:].astype(np.float32).astype(float)
                    changes=(now[0]-old[0],old[1]-now[1],history[-2][r,0]-history[-1][r,0])
                    rule=int(state["rule60" if j==2 else "rule75"][r])
                    desired=dose.allowed_action(rule,changes,parent,prefix,j)>>j
                if mode and accepted[r] and candidate[r]!=base[r]:
                    desired=int((candidate[r]>base[r])==(mode==1))
                picks[r]=dose.allowed_action(desired,(),parent,prefix,j)
        slot=t-start-2
        high=(picks&(1<<np.clip(slot,0,3)))!=0
        return ((slot==-2)&(candidate<base))|((slot>=0)&(slot<4)&np.where(high,candidate>base,candidate<base))
    trace,_=dose.pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,recovery_switch=switch,after_command=after_command)
    return trace


def run(root,seed,pilot):
    study=dose.pi.HistoricalStudy(seed,root/PROJECT)
    records,metrics=[],[]
    for stage in ("fit","check"):
        cases,arms=[],[]
        for world in dose.pi.WORLDS:
            info=dose.program(root,f"s{seed}",stage,world)
            days,members,code,_,state,original,baseline=info
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                paths,actions=f["paths"],f["actions"]
                np.testing.assert_array_equal(f["day"],days)
                np.testing.assert_array_equal(f["member"],members)
            with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as f:
                neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
            rows=np.flatnonzero(state["neighbors"]>0)
            ctx=[state[k][rows] for k in ("parent","at45","rule60","rule75")]
            starts=15+6*((code[rows]-1)//3)
            menu=np.tile(original,(len(PROGRAMS),1))
            rr=np.arange(len(days))
            for i,p in enumerate(PROGRAMS):
                menu[i,rows]=route(paths,actions,rows,starts,ctx,p)
                tr=paths[menu[i],rr]
                if p==(0,0,0):
                    np.testing.assert_array_equal(tr,baseline)
                if p==(1,0,0):
                    with np.load(root/cross.PROJECT/f"s{seed}"/f"{stage}_{world}_opposite.npz") as f:
                        np.testing.assert_array_equal(tr,f["trace"])
                if p==(2,1,2) and seed==10 and stage=="fit" and world=="raw":
                    np.testing.assert_array_equal(tr,live(study,stage,world,info,p))
                metrics.extend(budget.measures(tr,neutral,dict(seed=seed,stage=stage,world=world,program=i)))
            costs=[]
            for end in (95,120):
                off=budget.physical(neutral[:,:end])
                diff=budget.physical(paths[:,:,:end])-off
                diff[...,0]*=100/off[:,0].mean()
                costs.append(diff/len(rr))
            cases.append((days,members,code,None,np.stack(costs,axis=2).swapaxes(0,1),paths,neutral))
            arms.append(menu)
            dose.pi.publish(study.out/f"{stage}_{world}.npz",day=days,member=members,routes=menu)
            print(seed,stage,world,"physical route programs verified",flush=True)
            if pilot:
                return
        groups=dict(first=[i for i,p in enumerate(PROGRAMS) if p[1:]==(0,0)],
                    later=[i for i,p in enumerate(PROGRAMS) if not p[0]],all=list(range(27)))
        values={}
        for group,ids in groups.items():
            scores=np.array(bounds.components.bound(cases,[a[ids] for a in arms]))
            values[group]=scores
            for scope,v in zip(("shared","independent"),scores):
                records.append(dict(seed=seed,stage=stage,group=group,scope=scope,water=np.isfinite(v),
                                    saving=v if np.isfinite(v) else np.nan,half=v>=.5-1e-8))
        assert (values["all"]>=np.maximum(values["first"],values["later"])-2e-7).all()
    for name,table in (("bounds",records),("metrics",metrics)):
        pd.DataFrame(table).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,choices=range(10,15))
    parser.add_argument("--pilot",action="store_true")
    a=parser.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
