"""Rebuild post-delivery sensors and check every saved witness and global impossibility."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590.verify import scalar_case
from e581.verify import integrate
from e596 import partition as part


def physical(trace,end):
    air,nh,oxygen = np.moveaxis(trace[...,:end,:],-1,0)
    return np.stack((.25*air.sum(-1),15*(nh>4).sum(-1),15*(oxygen>2).sum(-1),nh.mean(-1)),axis=-1)


def global_test(meta,effects,fixed,scope):
    # Each physical vector already includes the fixed non-intervened cases at action zero.
    limit = np.tile(part.LIMIT,effects.shape[-1]//4)
    total = effects.sum(0)
    def possible(left):
        both = left[:,None]+(total-left)[None,:]
        return np.any((both<=limit+1e-10).all(-1))
    if (total<=limit+1e-10).all(-1).any():
        return True
    if scope=="constant":
        return False
    if scope=="fixed":
        return possible(effects[fixed].sum(0))
    for k in range(len(part.FIELDS)):
        v = meta[:,k]
        order = np.argsort(v,kind="stable")
        left = effects[order].cumsum(0)
        for i in np.flatnonzero(np.diff(v[order])>0):
            if possible(left[i]):
                return True
    return False


def verify(root,number):
    folder = HERE.parent/f"e{number}"
    bound = part.read(folder/"bounds.csv")
    log = part.read(folder/"choices.csv")
    metrics = part.read(folder/"metrics.csv")
    if number==597:
        active = log.dropna(subset=["parent"])
        for name,cols in {"plan":["parent"],"delivery":["delivery"],"joint":["parent","delivery"]}.items():
            units = active[active.group==name].groupby(["seed","horizon","scope",*cols])
            assert units[["col","threshold","left","right"]].nunique().le(1).all().all()
    checked = 0
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases = part.load(root,seed,stage)
            active = frame.program.notna().to_numpy()
            changes = frame.field.fillna(-1).to_numpy(int)
            sensors = np.zeros((len(frame),6))
            physical_effects = []
            for i,world in enumerate(part.late.tree.dose.pi.WORLDS):
                (day,member,routes,paths,neutral),code,parent = scalar_case(root,seed,stage,world)
                rr = np.arange(len(day))
                subset = frame[frame.world==world]
                program = subset.program.fillna(0).to_numpy(int)
                ids = np.column_stack([program,*[8*(program//8)+k for k in range(8)]])
                masks = routes[27+ids,rr[:,None]]
                hist = paths[masks[:,0],rr]
                selected = np.flatnonzero(code)
                t = 15+6*((code[selected]-1)//3)
                prefix = masks[selected,0]%2
                with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as src:
                    flow = src["actions"]
                low,high,_,_,base = flow[1+prefix,selected].T
                now = hist[selected,t-1,1:].astype(np.float32).astype(float)
                last = hist[selected,t-2,1:].astype(np.float32).astype(float)
                x = np.column_stack((now,now-last,.25*hist[selected,t-1,0],(high-base)+(low-base)))
                np.testing.assert_allclose(x,subset.iloc[selected][part.FIELDS].to_numpy(),atol=1e-9,rtol=0)
                sensors[subset.index[selected]] = x
                if number==597:
                    start = flow[0,selected]
                    applied = hist[selected,t-1,0]!=start[:,4]
                    signs = (start[:,1]-start[:,4])+(start[:,0]-start[:,4])
                    tags = np.where(signs==0,0,np.where(signs>0,1,3)+applied)
                sub = log.query("seed==@seed and stage==@stage and world==@world")
                fields = ["horizon","mode"] if number==596 else ["horizon","group","scope"]
                for names,decisions in sub.groupby(fields):
                    records = decisions.set_index(["day","member"]).loc[list(zip(day,member))]
                    if number==597:
                        np.testing.assert_array_equal(tags,records.iloc[selected].delivery)
                    col = records.col.to_numpy(int)
                    side = np.ones(len(day),bool)
                    frozen = (col==-2)&(subset.field.fillna(-1).to_numpy()>=0)
                    values = sensors[subset.index]
                    side[frozen] = values[frozen,subset.field.to_numpy()[frozen].astype(int)]<=subset.threshold.to_numpy()[frozen]
                    free = col>=0
                    side[free] = values[free,col[free]]<=records.threshold.to_numpy()[free]
                    labels = np.where(side,records.left,records.right)
                    np.testing.assert_array_equal(labels,records["tail"])
                    trace = paths[masks[rr,labels],rr]
                    keep = (metrics.seed==seed)&(metrics.stage==stage)&(metrics.world==world)
                    for k,v in zip(fields,names):
                        keep &= metrics[k]==v
                    for row in metrics[keep].itertuples():
                        off = integrate(neutral,row.end)
                        delta = integrate(trace,row.end)-off
                        saving = -100*delta[0]/off[0]
                        assert saving>=.5-1e-9 and (delta[1:]<=part.LIMIT[1:]+1e-9).all()
                        np.testing.assert_allclose(np.r_[delta,saving],[row.air,row.nh,row.do,row.mean_nh,row.saving],atol=1e-8,rtol=0)
                        checked+=1
                if number==596:
                    pieces = []
                    for end in (95,120,191):
                        base_cost = physical(neutral,end)
                        e = (physical(paths[:,:,:end],end)[masks,rr[:,None]]-base_cost[:,None])/len(rr)
                        e[:,:,0] *= 100/base_cost[:,0].mean()
                        pieces.append(e)
                    physical_effects.append(np.concatenate(pieces,axis=-1))
            if number==596:
                x = sensors[active]
                frozen = (changes<0)|(sensors[np.arange(len(frame)),changes]<=frame.threshold.to_numpy())
                for horizon in ("original","long"):
                    a,b = [e[:,:,:8 if horizon=="original" else 12] for e in physical_effects]
                    effects = np.concatenate([np.concatenate([a,0*a],axis=-1),np.concatenate([0*b,b],axis=-1)])
                    # Inactive tails follow identical physics, shift them into all candidate choices.
                    held = effects[~active,0].sum(0)
                    e = effects[active].copy()
                    e[0] += held
                    for scope in ("constant","fixed","free"):
                        mode = "global_"+scope
                        expected = bound.query("seed==@seed and stage==@stage and horizon==@horizon and mode==@mode").iloc[0].feasible
                        assert global_test(x,e,frozen[active],scope)==expected
    assert checked==len(metrics)
    print(number,checked,"raw physical endpoints reproduced")


if __name__=="__main__":
    verify(Path(sys.argv[1]),int(sys.argv[2]))
