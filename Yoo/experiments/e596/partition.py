"""Test attainable joint constraints under frozen and free single sensor splits."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e595 import late
from e581.verify import integrate

PROJECT = "e596_sensor_split_feasibility"
FIELDS = list(late.tree.FEATURES)
CTX = ["day","parent","field_old","threshold_old","left_old","right_old"]
LIMIT = np.array([-.5,0.,0.,.05])


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def load(root,seed,stage):
    prior = read(late.stump.HERE/"decisions.csv").query("seed==@seed and stage==@stage and method=='free_tree'")
    after = read(late.HERE/"decisions.csv").query("seed==@seed and stage==@stage and method=='after'")
    keys = ["seed","stage","world","day","member"]
    context = prior[keys+["parent","field","threshold","left","right"]]
    logs = after.merge(context,on=keys,suffixes=("","_old"),validate="one_to_one")
    assert len(logs)==len(after)
    reference = read(late.HERE/"metrics.csv").query("seed==@seed and stage==@stage and method=='after'")
    frames,cases = [],[]
    for world in late.tree.dose.pi.WORLDS:
        day,member,routes,paths,off = late.early.expanded_case(root,seed,stage,world)
        rr = np.arange(len(day))
        frame = logs.query("world==@world").set_index(["day","member"]).reindex(pd.MultiIndex.from_arrays([day,member],names=["day","member"])).reset_index()
        frame["world"] = world
        prog = frame.program.fillna(0).to_numpy(int)
        masks = routes[27+late.options(prog).T,rr]
        saved = frame["tail"].fillna(0).to_numpy(int)
        trace = paths[masks[saved,rr],rr]
        for row in reference[reference.world==world].itertuples():
            diff = integrate(trace,row.end)-integrate(off,row.end)
            np.testing.assert_allclose(diff,[row.air,row.nh,row.do,row.mean_nh],atol=1e-8,rtol=0)
        cases.append((day,member,masks,paths,off))
        frames.append(frame)
    frame = pd.concat(frames,ignore_index=True)
    return frame,cases


def sides(frame):
    col = frame.field.fillna(-1).to_numpy(int)
    x = frame[FIELDS].to_numpy(float)
    return (col<0) | (x[np.arange(len(col)),col] <= frame.threshold.to_numpy())


def splits(frame,scope):
    single = np.ones(len(frame),bool)
    yield -1,0.,single
    if scope=="fixed":
        yield -2,0.,sides(frame)
    if scope=="free":
        for field,name in enumerate(FIELDS):
            values = frame[name].to_numpy(float)
            for cut in np.unique(values)[:-1]:
                yield field,cut,values<=cut


def options(frame,cost,scope):
    full = cost.sum(0)
    menu,seen = [],set()
    distinct = set()
    for col,threshold,side in splits(frame,scope):
        key = side.tobytes()
        if key in distinct:
            continue
        distinct.add(key)
        left = cost[side].sum(0)
        right = full-left
        for a in range(9):
            for b in (range(9) if side.any() and not side.all() else [a]):
                effect = left[a]+right[b]
                k = tuple(effect.ravel())
                if k not in seen:
                    menu.append(((col,threshold,a,b),effect))
                    seen.add(k)
    return menu


def schedule(frame,cost,mode):
    level,scope = mode.split("_")
    active = frame.program.notna().to_numpy()
    held = cost[~active,0].sum(0)
    groups = ([np.flatnonzero(active)] if level=="global" else
              [rows.index.to_numpy() for _,rows in frame.loc[active].groupby(CTX,sort=True)])
    menus = [options(frame.loc[g],cost[g],scope) for g in groups]
    effects = np.stack([v for menu in menus for _,v in menu])
    limit = np.broadcast_to(LIMIT,held.shape)-held
    if len(groups)==1:
        feasible = (effects <= limit+1e-10).all(axis=(1,2))
        if not feasible.any():
            return None
        picks = [np.flatnonzero(feasible)[0]]
    else:
        size = [len(m) for m in menus]
        ids = np.repeat(np.arange(len(groups)),size)
        n = len(ids)
        assign = csr_matrix((np.ones(n),(ids,np.arange(n))),shape=(len(groups),n))
        res = milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(0.,1.),
                   constraints=[LinearConstraint(assign,1,1),
                                LinearConstraint(csr_matrix(effects.reshape(n,-1).T),-np.inf,limit.ravel())],
                   options=late.early.evening.period.grouped.OPTIONS)
        if res.status==2:
            return None
        assert res.success,res.message
        selected = np.flatnonzero(res.x.round())
        np.testing.assert_array_equal(ids[selected],np.arange(len(groups)))
        picks = selected-np.r_[0,np.cumsum(size)[:-1]]
    rules = np.tile([-1.,0.,0.,0.],(len(frame),1))
    for ix,menu,pick in zip(groups,menus,picks):
        rules[ix] = menu[pick][0]
    return rules


def audit(frame,cases,rules,horizon,key):
    col,cut,left,right = rules.T
    side = np.ones(len(frame),bool)
    fixed = col==-2
    side[fixed] = sides(frame)[fixed]
    free = col>=0
    side[free] = frame[FIELDS].to_numpy()[free,col[free].astype(int)]<=cut[free]
    ids = np.where(side,left,right).astype(int)
    results = []
    for world,case in zip(late.tree.dose.pi.WORLDS,cases):
        day,member,masks,paths,off = case
        rr = np.arange(len(day))
        tail = ids[frame.world==world]
        trace = paths[masks[tail,rr],rr]
        for end in late.early.evening.scenarios(horizon):
            base = integrate(off,end)
            diff = integrate(trace,end)-base
            saving = -100*diff[0]/base[0]
            assert (diff[1:]<=LIMIT[1:]+1e-9).all() and saving>=.5-1e-9,(key,world,end,diff,saving)
            results.append(dict(**key,world=world,end=end,saving=saving,**dict(zip(("air","nh","do","mean_nh"),diff))))
    roles = frame.loc[:,["world","day","member"]].assign(col=col.astype(int),threshold=cut,left=left.astype(int),right=right.astype(int),tail=ids)
    return results,roles.assign(**key)


def run(root,seed,pilot):
    bounds,metrics,witness = [],[],[]
    for stage in ("fit","check"):
        frame,cases = load(root,seed,stage)
        active = frame.dropna(subset=["program"])
        for _,group in active.groupby(CTX):
            assert len(group[["field","threshold","left","right"]].drop_duplicates())==1
        sizes = active.groupby(CTX).size()
        for horizon in ("original","long"):
            parts = [late.early.evening.effects(c,horizon) for c in cases]
            cost = np.concatenate([np.concatenate((parts[0],np.zeros_like(parts[0])),axis=2),
                                   np.concatenate((np.zeros_like(parts[1]),parts[1]),axis=2)])
            for mode in ("global_constant","global_fixed","global_free","context_constant","context_fixed","context_free"):
                key = dict(seed=seed,stage=stage,horizon=horizon,mode=mode)
                rules = schedule(frame,cost,mode)
                bounds.append(dict(**key,feasible=rules is not None,contexts=len(sizes),singletons=(sizes==1).sum()))
                if rules is not None:
                    physical,saved = audit(frame,cases,rules,horizon,key)
                    metrics.extend(physical)
                    witness.append(saved)
            if pilot:
                return
    out = root/PROJECT/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(bounds).to_csv(out/"bounds.csv",index=False)
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    pd.concat(witness).to_csv(out/"choices.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics","choices"):
            pd.concat([read(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
