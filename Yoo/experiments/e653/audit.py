"""Trace sensor timing and both decisions from actual deliveries to endpoint costs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from feedback_program import HERE, policy, prev


def run(root):
    opt = prev.options
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    centers = pd.read_csv(HERE.parent/"e647/centers.csv").query("method=='both'").groupby(["cutoff","minute"])
    centers = {k:(np.stack([np.fromstring(c,sep="|") for c in g.sort_values("state").center]),
                  np.fromstring(g.scale.iloc[0],sep="|")) for k,g in centers}
    def label(path,t,cut,minute):
        if (cut,minute) not in centers:
            return 0
        air,nh,do = path[t-1]
        x = np.r_[np.round(air/4),np.round([nh,do,nh-path[t-2,1],do-path[t-2,2]],2)]
        c,s = centers[cut,minute]
        return np.sum(((x-c)/s)**2,axis=1).argmin()
    rules = pd.read_csv(HERE/"rules.csv",dtype={"early":str,"late":str}).set_index(["cutoff","width"])
    logs = pd.read_csv(HERE/"decisions.csv").groupby(policy.KEY+["width"])
    scores = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["width","method","end"])
    for key in calendar.groups:
        day,member,paths,off,_,_ = opt.cell(root,key,calendar,feedback)
        ids = pd.MultiIndex.from_arrays([day,member],names=policy.ID)
        _,_,codes,_,_,_ = policy.plant.load(root,key,calendar)
        for width in (3,4):
            group = logs.get_group((*key,width)).set_index(policy.ID).loc[ids].reset_index()
            chosen,shuffle = [],{}
            for i,r in enumerate(group.itertuples()):
                t = 15+6*((codes[i]-1)//3) if codes[i] else 2
                x = label(paths[0,i],t,r.cutoff,45)
                table = rules.loc[(r.cutoff,width)]
                p = int(table.early[x])
                act,second = 9,-1
                if p<3:
                    second = label(paths[2*p,i],t+1,r.cutoff,60)
                    act = 2*p+int(table.late[second])
                assert (x,p,second,act)==(r.state,r.parent,r.reached,prev.MENU[r.arm])
                different = np.all(np.any(paths[:6,i,:,0]!=paths[act,i,:,0],axis=1))
                assert bool(r.novel)==bool(act==9 and different)
                chosen.append(act)
                avail = tuple(paths[1:6:2,i,t+1,0]>paths[0:6:2,i,t+1,0])
                shuffle.setdefault((r.day,r.category,avail),[]).append(i)
            chosen = np.array(chosen)
            for end in policy.first.ENDS:
                def cost(path):
                    a,n,d = path[:end].T
                    return np.array([a.sum()/4,15*(n>4).sum(),15*(d>2).sum(),n.mean()])
                base = np.mean([cost(path) for path in off],axis=0)
                total = np.zeros(4)
                for rows in shuffle.values():
                    for j in rows:
                        total += np.mean([cost(paths[chosen[j],i]) for i in rows],axis=0)
                direct = np.sum([cost(paths[a,i]) for i,a in enumerate(chosen)],axis=0)
                for method,value in (("sensor",direct),("matched",total)):
                    delta = value/len(day)-base
                    expected = scores.loc[(*key,width,method,end)]
                    saving = -100*delta[0]/base[0]
                    np.testing.assert_allclose(np.r_[delta,saving],expected[policy.first.FIELDS+["saving"]].to_numpy(float),atol=1e-8)
                    assert bool(expected.half)==bool(saving>=.5-1e-9 and (delta[1:]<=policy.LIMIT[1:]+1e-9).all())
    print(f"Verified {len(scores)} physical endpoint records and all reached decisions.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
