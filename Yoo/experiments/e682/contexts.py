"""Compute the directional permissions known at 45 minutes and the matched donor paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e679"))
import expanded as prior
from all_prefixes import sources,reached,PROJECT
from e590.early import NEXT
from e595.late import options

LOW,HIGH,BOTH = range(3)
CONTEXTS = [(first,permitted) for first in (0,1) for permitted in (LOW,HIGH,BOTH)]


def native_context(root,key,records,day,member,code):
    seed,stage,world = key
    ids = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
    params = [t.get_group(key).set_index(["day","member"]).reindex(ids) for t in records]
    offered = params[0][[f"a{j}" for j in range(5)]].fillna(0).to_numpy(int)
    previous = params[1].program.fillna(0).to_numpy(int)
    rr = np.arange(len(day))
    programs = options(previous)[rr[:,None],offered]
    suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
    with np.load(root/"e496_cross_policy_costs"/f"s{seed}"/f"{stage}_{world}_close.npz") as f:
        parent = f["mask"][:,None]
        np.testing.assert_array_equal(day,f["day"])
    with np.load(root/"e416_four_flow_choices"/suffix) as f:
        commands = f["actions"][:3]  # Only nodes before the 30 and 45 minute supplies.
    low,high = commands[0,:,:2].T
    desired = np.where((programs//8==0)|(low==high)[:,None],parent%2,programs//8-1)
    first = NEXT[0,parent,0,desired]
    assert (first==first[:,:1]).all()
    a,b,base = commands[1+first[:,0],rr][:,[0,1,4]].T
    later = np.where((a==b)[:,None],(parent>>1)%2,
                     np.where((programs&4)>0,(a==base)[:,None],(b==base)[:,None]))
    prefix = NEXT[1,parent,first,later.astype(int)]
    use = code>0
    with np.load(root/"e624_ranked_recovery_branches"/suffix) as f:
        np.testing.assert_array_equal(f["masks"][use]%4,prefix[use])
    high = (prefix&2)!=0
    permitted = np.where(high.all(axis=1),HIGH,np.where(high.any(axis=1),BOTH,LOW))
    return np.where(use,3*first[:,0]+permitted,BOTH)


def inputs(code,paths,off):
    rr = np.arange(len(code))
    time = np.where(code,15+6*((code-1)//3),2)
    observed = []
    for trace in paths[::2]:
        pairs = [prior.cluster.sensors(trace[rr,time+j-2],trace[rr,time+j-1]) for j in range(3)]
        observed.append(np.column_stack(pairs))
    ref = np.stack([prior.physical(off,end) for end in prior.nearby.ENDS],axis=1)
    full = np.stack([prior.physical(paths,end) for end in prior.nearby.ENDS],axis=2).transpose(1,0,2,3)
    return np.stack(observed,axis=1),full-ref[:,None]


def native(root,bank):
    records = [pd.read_csv(HERE.parent/path).query("method==@method").groupby(prior.nearby.policy.KEY)
               for path,method in (("e616/decisions.csv","table"),("e595/decisions.csv","after"))]
    logs = reached.logs()
    contexts = np.zeros(len(bank.frame),int)
    features = np.empty((len(bank.frame),6,15))
    for key,rows in bank.frame.groupby(prior.nearby.policy.KEY).indices.items():
        day,member,code,_,off,release,_ = sources(root,key,logs)
        np.testing.assert_array_equal(bank.frame.day.iloc[rows],day)
        np.testing.assert_array_equal(bank.frame.member.iloc[rows],member)
        contexts[rows] = native_context(root,key,records,day,member,code)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            paths = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
        x,delta = inputs(code,paths,off)
        np.testing.assert_allclose(delta,bank.delta[rows],atol=1e-9,rtol=0)
        features[rows] = x
    np.testing.assert_array_equal(features,prior.observations(root,bank))
    return features,contexts


def project(first,permitted):
    arm = np.arange(12)
    ranks = arm//4 if permitted==BOTH else np.full(12,permitted)
    return first*12+4*ranks+arm%4


def read(root):
    frames,features,deltas = [],[],[]
    for seed in range(10,15):
        for world in ("raw","refit"):
            src = root/"e678_unique_prefix_donors"/f"s{seed}"/world
            for ref in sorted(src.glob("batch_*.npz")):
                with np.load(ref) as f:
                    available = f["code"]>0
                    day,member,off,code = (f[k][available] for k in ("day","member","neutral","code"))
                    eligible = f["eligible"][available]
                    earlier = f["traces"]
                path = root/"e681_both_first_supplies"/f"s{seed}"/world/ref.name
                with np.load(path) as f:
                    for k,v in (("day",day),("member",member),("code",code)):
                        np.testing.assert_array_equal(f[k],v)
                    paths = f["paths"]
                if not len(day):
                    continue
                frames.append(pd.DataFrame(dict(seed=seed,world=world,day=day,member=member)))
                observed,outcome = [],[]
                for first,mask in CONTEXTS:
                    selected = paths[project(first,mask)]
                    x,d = inputs(code,selected,off)
                    if eligible.any():
                        a,b = prior.components(code[eligible],earlier,off[eligible])
                        np.testing.assert_array_equal(x[eligible],a)
                        np.testing.assert_allclose(d[eligible],b,atol=1e-9,rtol=0)
                    observed.append(x)
                    outcome.append(d)
                features.append(np.stack(observed))
                deltas.append(np.stack(outcome))
    frame = pd.concat(frames,ignore_index=True)
    assert len(frame)==1720 and not frame.duplicated(["seed","world","day","member"]).any()
    assert (frame.groupby(["seed","world","day"]).size()==5).all()
    x,delta = np.concatenate(features,axis=1),np.concatenate(deltas,axis=1)
    return [prior.Donors(frame,fx,d,pd.DataFrame()) for fx,d in zip(x,delta)]
