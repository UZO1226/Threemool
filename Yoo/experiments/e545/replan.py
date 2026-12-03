"""Learn 45-minute guarded doses and update remaining decisions on reached sensor states."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e544 import available
from e545.history import PROJECT, old

first = available.first
policies = first.dose.policies
WORLDS = first.pi.WORLDS
OPTIONS = np.arange(36)
METHODS = ("reference","first_only","plan","replan")
PERMS = np.array(list(permutations(range(5))))


@dataclass
class Data:
    day: np.ndarray
    member: np.ndarray
    code: np.ndarray
    features: np.ndarray
    delta: np.ndarray
    neutral: np.ndarray
    flow: np.ndarray


def summarize(day,member,code,paths,neutral):
    # All feature windows stop before that slot's command.
    step = np.where(code,15+6*((code-1)//3),6)
    row = np.arange(len(day))
    data,flow = [],[]
    for slot in range(3):
        k = step+slot
        now,prev = paths[:,row,k-1],paths[:,row,k-2]
        h = now[:,:,1:].astype(np.float32).astype(float)
        old_h = prev[:,:,1:].astype(np.float32).astype(float)
        first_air = sum(paths[:,row,step-i,0] for i in (1,2,3))*.25
        data.append(np.dstack((h,h-old_h,now[:,:,0],prev[:,:,0]-now[:,:,0],first_air,
                               np.broadcast_to(step,first_air.shape))))
        flow.append(paths[:,row,k,0])
    off = np.stack([first.measure(neutral[:,:end]) for end in (95,120)],axis=1)
    delta = np.stack([first.measure(paths[:,:,:end]) for end in (95,120)],axis=2)-off
    return Data(np.array(day,dtype="datetime64[D]"),member,code,np.stack(data),delta,off,np.stack(flow))


def history(root,seed,world,pilot):
    records = []
    for src in sorted((root/old.PROJECT/f"s{seed}"/world).glob("batch_*.npz")):
        with np.load(src) as f:
            d,m,c,n,actions = (f[k] for k in ("day","member","code","neutral","actions"))
            p = np.empty((24,len(d),120,3))
            p[f["masks"]] = f["paths"]
        with np.load(root/"e506_third_delivery_history"/f"s{seed}"/world/src.name) as f:
            for k,v in (("day",d),("member",m),("code",c)):
                np.testing.assert_array_equal(f[k],v)
            p[f["masks"]] = f["paths"]
        for j in (15,*range(8)):
            fpath = root/PROJECT/f"s{seed}"/world/f"{src.stem}_{j}.npz"
            with np.load(fpath) as f:
                for k,v in (("day",d),("member",m),("code",c)):
                    np.testing.assert_array_equal(f[k],v)
                p[j if j==15 else 16+j] = f["trace"]
        keep = np.flatnonzero(c)
        if len(keep):
            data = summarize(d[keep],m[keep],c[keep],p[:,keep],n[keep])
            records.append((data,actions[1:3,keep,4]))
        if pilot:
            break
    def join(key,axis):
        return np.concatenate([getattr(z,key) for z,_ in records],axis=axis)
    data = Data(join("day",0),join("member",0),join("code",0),join("features",2),
                join("delta",1),join("neutral",0),join("flow",2))
    return Donors(data,np.concatenate([base for _,base in records],axis=1))


class Donors:
    def __init__(self,data,base):
        self.data = data
        self.base = base
        self.rows = np.arange(len(data.day))

    @lru_cache(maxsize=256)
    def menu(self,parent,prefix,rule60,rule75):
        bit = prefix%2
        flag = prefix//2
        d,r = self.data,self.rows
        base = self.base[bit]
        low,high = d.flow[0,bit],d.flow[0,bit+2]
        np.testing.assert_array_equal((base==low)|(base==high),True)
        current = high if flag else low
        opposite = low if flag else high
        reverse = first.dose.allowed_action(1-flag,(),parent,bit,1)//2
        switch = (current==base)&(opposite!=base)&(reverse!=flag)
        zero_bit = np.where(current==base,flag,1-flag)
        half = d.flow[0,16+bit]
        has_half = (half>base) if flag else (half<base)
        # Every nominal 60/75 prefix maps to an exactly simulated physical path.
        out = np.empty((36,len(r)),int)
        for dose in range(4):
            nominal = np.where(switch & (dose==3),1-flag,flag)
            full_bit = zero_bit if dose in (1,2) else nominal
            def physical(suffix):
                return np.where((dose==1)&has_half,16+bit+2*suffix,bit+2*full_bit+4*suffix)
            for flag60,flag75 in product(range(3),repeat=2):
                prefix_now = bit+2*nominal
                suffix = np.zeros_like(r)
                for slot,f,rule in ((2,flag60,rule60),(3,flag75,rule75)):
                    primitive = physical(suffix)
                    x = d.features[slot-1,primitive,r]
                    # Positive NH rise, DO decline or flow decline can request high.
                    signals = x[:,2],-x[:,3],x[:,5]
                    use = rule if f==0 else f-1
                    h = np.broadcast_to(policies.high(use,signals,(parent>>slot)&1),len(r))
                    nxt = np.empty_like(r)
                    for pre in np.unique(prefix_now):
                        for v in (0,1):
                            sel = (prefix_now==pre)&(h==v)
                            if sel.any():
                                nxt[sel] = first.dose.allowed_action(v,(),parent,int(pre),slot)
                    prefix_now = nxt
                    suffix = nxt//4
                out[9*dose+3*flag60+flag75] = physical(suffix)
        for slot,groups in ((0,[OPTIONS]),(1,OPTIONS.reshape(4,9)),(2,OPTIONS.reshape(12,3))):
            for group in groups:
                features = d.features[slot,out[group[0]],r]
                for i in group[1:]:
                    np.testing.assert_array_equal(d.features[slot,out[i],r],features)
        return out

    @lru_cache(maxsize=2)
    def extras(self,bit):
        d = self.data
        return np.stack((self.base[bit],d.flow[0,bit]+d.flow[0,bit+2]-2*self.base[bit]),axis=1)


def neighbors(hist,rows,date,blocked,query):
    dates = hist.data.day
    keep = np.flatnonzero((dates+1<date)&~np.isin(dates,blocked))
    if not len(keep):
        return keep
    features = rows[keep]
    scale = features.std(0)
    scale[scale<1e-8] = 1.
    dist = np.square((features-query)/scale).sum(1)
    # Tie break is by date and member, independent of the archive batch order.
    ordered = keep[np.lexsort((hist.data.member[keep],dates[keep].astype(int),dist))]
    _,index = np.unique(dates[ordered],return_index=True)
    near = ordered[np.sort(index)[:5]]
    assert (dates[near]+1<date).all() and not np.isin(dates[near],blocked).any()
    return near


def choose(histories,ctx,slot,ids,preferred,x,date,blocked):
    order = np.r_[preferred,ids[ids!=preferred]]
    assert preferred in ids
    costs,volumes = [],[]
    count, latest = 5, np.datetime64("1900-01-01")
    for hist in histories:
        menu = hist.menu(*ctx)
        r = hist.rows
        reached = menu[order[0]]
        features = hist.data.features[slot,reached,r]
        # All eligible commands share the observed prefix.
        features = np.column_stack((features,hist.extras(ctx[1]%2)))
        near = neighbors(hist,features,date,blocked,x)
        if not len(near):
            return preferred,0,None
        count = min(count,len(near))
        latest = max(latest,hist.data.day[near].max())
        costs.append(hist.data.delta[menu[order][:,near],near].mean(1))
        volumes.append(hist.data.neutral[near,:,0].mean(0))
    score = policies.seq.cal.scores(np.stack(costs),np.stack(volumes))
    _,(index,) = policies.fb.prior.direct.best_index(score)
    return int(order[index]),count,latest


def verify_online(study,stage,world,code,state,original,histories,expected,choose_command=choose):
    """Choose commands inside the simulator from sensors and the current guard."""
    dates = np.repeat(np.array(study.dates[stage],dtype="datetime64[D]"),5)
    blocked = np.unique(np.r_[dates-1,dates,dates+1])
    start = np.where(code,12+6*((code-1)//3),120)
    step = start+3
    supported = state["neighbors"]>0
    current = original.copy()
    plan = np.zeros(len(code),int)
    extra = np.zeros((len(code),2))
    guard = first.pi.recovery_brake(study.forecast)
    def update(t,obs,log,base,goal):
        now_water = policies.fb.water(obs).astype(float)
        for slot in range(3):
            rs = np.flatnonzero(supported & (step+slot==t))
            if not len(rs):
                continue
            preview = getattr(choose_command,"choose_with_flows",None)
            if slot==0 or preview is not None:
                actor = study.agent.act_det(obs)[:,0]
                wanted = first.pi.limits(base,goal,"both")
                update_rows = (t>=start)&(wanted!=base)
                proposal = actor.copy()
                proposal[update_rows] = first.pi.request_for(wanted[update_rows],base[update_rows],actor.dtype)
                cmd,_ = guard(obs,proposal,study.envs[world])
                candidate = first.pi.old.action_to_air(cmd)
                diff = candidate-base
                usable = update_rows & first.pi.inside(diff,wanted-base)
                if slot==0:
                    extra[rs,0] = base[rs]
                    extra[rs,1] = np.where(usable,diff,0.)[rs]
            for r in rs:
                ctx = (int(state["parent"][r]),int(state["at45"][r])%4,
                       int(state["rule60"][r]),int(state["rule75"][r]))
                delta = now_water[r]-log[-2][r,1:].astype(np.float32).astype(float)
                flow = log[-1][r,0]
                drop = log[-2][r,0]-flow
                early_air = sum(log[step[r]-i][r,0] for i in (1,2,3))*.25
                x = np.r_[now_water[r],delta,flow,drop,early_air,step[r],extra[r]]
                width = (36,9,3)[slot]
                first_id = (plan[r]//width)*width
                ids = OPTIONS[first_id:first_id+width]
                if slot and preview is not None:
                    flows = np.full(3,base[r],dtype=float)
                    for flag,rule in enumerate((ctx[slot+1],0,1)):
                        command = first.dose.allowed_action(rule,(delta[0],-delta[1],drop),
                                                            ctx[0],int(current[r]),slot+1)
                        high = bool(command & (1<<(slot+1)))
                        if usable[r] and (diff[r]>0 if high else diff[r]<0):
                            flows[flag] = candidate[r]
                    plan[r],_,_ = preview(histories,ctx,slot,ids,plan[r],x,dates[r],blocked,flows)
                else:
                    plan[r],_,_ = choose_command(histories,ctx,slot,ids,plan[r],x,dates[r],blocked)
                mode = plan[r]//9
                if slot==0:
                    prefix = ctx[1]
                    bit = prefix//2
                    signed = extra[r,1]
                    if mode==3 and signed and bit!=int(signed>0):
                        prefix = first.dose.allowed_action(int(signed>0),(),ctx[0],prefix%2,1)
                    current[r] = prefix
                else:
                    flag = (plan[r]//3)%3 if slot==1 else plan[r]%3
                    rule = ctx[slot+1] if flag==0 else flag-1
                    current[r] = first.dose.allowed_action(rule,(delta[0],-delta[1],drop),
                                                          ctx[0],int(current[r]),slot+1)
        return goal

    def weight(t):
        return np.where(supported & (step==t),np.take([1.,.5,0.,1.],plan//9),1.)

    def switch(t,obs,log,base,goal,candidate,accepted):
        slot = t-start-2
        high = (current & (1 << np.clip(slot,0,3))) != 0
        return ((slot==-2)&(candidate<base)) | ((slot>=0)&(slot<4)&np.where(high,candidate>base,candidate<base))

    tr,_ = first.pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                             flow_target=update,recovery_switch=switch,recovery_weight=weight)
    np.testing.assert_array_equal(tr,expected)


def evaluate(root,seed,stage,world,study,histories,choose_command=choose):
    case,menu,_ = available.add_direction(root,study,seed,stage,world)
    d,m,c,_,state,original,trace0 = first.dose.program(root,f"s{seed}",stage,world)
    data = summarize(d,m,c,case[5],case[6])
    with np.load(root/"e541_feedback_magnitude"/f"s{seed}"/f"{stage}_{world}_full.npz") as f:
        audit = f["audit"]
    np.testing.assert_array_equal(case[5][menu[0],np.arange(len(d))],trace0)
    test = np.unique(data.day)
    blocked = np.unique(np.r_[test-1,test,test+1])
    plans = {k:np.zeros(len(d),int) for k in METHODS}
    log = []
    for r in np.flatnonzero(state["neighbors"]):
        ctx = tuple(int(state[k][r]) for k in ("parent","at45","rule60","rule75"))
        ctx = (ctx[0],ctx[1]%4,*ctx[2:])
        if stage == "fit":
            bank = histories[list(WORLDS).index(world)]
            same = np.flatnonzero((bank.data.day==data.day[r]) & (bank.data.member==m[r]) &
                                  ((bank.data.code-1)//3==(c[r]-1)//3))
            if len(same):
                donor, = same
                primitive = bank.menu(*ctx)[:,donor]
                np.testing.assert_array_equal(bank.data.flow[:,primitive,donor],data.flow[:,menu[:,r],r])
                np.testing.assert_allclose(bank.data.delta[primitive,donor],data.delta[menu[:,r],r],rtol=0,atol=1e-8)
        t = 15+6*((c[r]-1)//3)
        base,goal,candidate = audit[r,t]
        wanted = first.pi.limits(base,goal,"both")
        signed = candidate-base if first.pi.inside(candidate-base,wanted-base) else 0.
        def pick(slot,ids,pref):
            x = data.features[slot,menu[pref,r],r]
            np.testing.assert_array_equal(data.features[slot,menu[ids,r],r],np.broadcast_to(x,(len(ids),len(x))))
            query = np.r_[x,base,signed]
            preview = getattr(choose_command,"choose_with_flows",None)
            if slot and preview is not None:
                candidates = ids[::3] if slot==1 else ids
                flows = data.flow[slot,menu[candidates,r],r]
                return preview(histories,ctx,slot,ids,pref,query,data.day[r],blocked,flows)
            return choose_command(histories,ctx,slot,ids,pref,query,data.day[r],blocked)
        fixed,n,_ = pick(0,OPTIONS[::9],0)
        best,n2,last = pick(0,OPTIONS,0)
        assert n==n2
        arm = best//9
        at60,_,_ = pick(1,OPTIONS[9*arm:9*arm+9],best) if n else (best,0,None)
        at75,_,_ = pick(2,OPTIONS[3*(at60//3):3*(at60//3)+3],at60) if n else (at60,0,None)
        plans["first_only"][r],plans["plan"][r],plans["replan"][r] = fixed,best,at75
        log.append(dict(seed=seed,stage=stage,world=world,day=d[r],member=m[r],history=n,
                        latest=last,first_only=fixed,plan=best,at60=at60,replan=at75,
                        delta45=data.flow[0,menu[best,r],r]-data.flow[0,menu[0,r],r],
                        update60=data.flow[1,menu[at60,r],r]-data.flow[1,menu[best,r],r],
                        update75=data.flow[2,menu[at75,r],r]-data.flow[2,menu[at60,r],r]))
        for a,b,stop in ((best,at60,t+1),(at60,at75,t+2)):
            np.testing.assert_array_equal(case[5][menu[a,r],r,:stop],case[5][menu[b,r],r,:stop])
    if seed == 10 and world == "raw":
        verify_online(study,stage,world,c,state,original,histories,case[5][menu[plans["replan"],np.arange(len(d))],np.arange(len(d))],choose_command)
    return data,menu,plans,log


def metrics(data,cost,key):
    out = []
    for j,end in enumerate((95,120)):
        delta = cost[:,j].mean(0)
        pct = -100*delta[0]/data.neutral[:,j,0].mean()
        water = (delta[1:] <= np.array([0.,0.,.05])+1e-9).all()
        out.append(dict(**key,end=end,saving=pct,air=delta[0],nh=delta[1],do=delta[2],
                        mean_nh=delta[3],water=water,half=water and pct>=.5-1e-9))
    return out


def matched(cells):
    day = cells[0][0].day
    np.testing.assert_array_equal(day,cells[1][0].day)
    costs = [np.zeros_like(cell[0].neutral) for cell in cells]
    counts = []
    for date in np.unique(day):
        r = np.flatnonzero(day==date)
        assert len(r)==5
        allowed = np.ones(len(PERMS),bool)
        effects = []
        for data,menu,plans,_ in cells:
            np.testing.assert_array_equal(data.member[r],np.arange(5))
            labels = plans["replan"][r][PERMS]
            path = menu[labels,r]
            # Compare corrections to the original command on the same reached state.
            signs = []
            for slot,default in enumerate((np.zeros_like(labels),9*(labels//9),3*(labels//3))):
                signs.append(np.sign(data.flow[slot,path,r]-data.flow[slot,menu[default,r],r]))
            pattern = np.stack(signs,axis=2)
            for direction in (-1,1):
                count = (pattern==direction).sum(1)
                allowed &= (count==count[0]).all(1)
            effects.append(data.delta[path,r])
        assert allowed[0]
        for dst,eff,cell in zip(costs,effects,cells):
            np.testing.assert_array_equal(eff[0],cell[0].delta[cell[1][cell[2]["replan"][r],r],r])
            dst[r] = eff[allowed].mean(0)
        counts.append(dict(day=date,permutations=int(allowed.sum()),
                           distinct_outcomes=len(np.unique(np.stack(effects,axis=1)[allowed].reshape(allowed.sum(),-1),axis=0))))
    return costs,counts


def run(root,seed,pilot):
    study = first.pi.HistoricalStudy(seed,root/first.PROJECT)
    histories = [history(root,seed,w,pilot) for w in WORLDS]
    dst = root/PROJECT/f"s{seed}"
    records,logs,blocks = [],[],[]
    for stage in ("fit","check"):
        cells = [evaluate(root,seed,stage,w,study,histories) for w in WORLDS]
        random,perms = matched(cells)
        blocks.extend(dict(seed=seed,stage=stage,**p) for p in perms)
        for world,(data,menu,plans,log),expected in zip(WORLDS,cells,random):
            logs.extend(log)
            rows = np.arange(len(data.day))
            for method,plan in plans.items():
                records.extend(metrics(data,data.delta[menu[plan,rows],rows],dict(seed=seed,stage=stage,world=world,method=method)))
            records.extend(metrics(data,expected,dict(seed=seed,stage=stage,world=world,method="matched")))
        print(seed,stage,"causal prefixes, matched counts and donor dates verified",flush=True)
    if pilot:
        assert any(r["history"]>0 for r in logs)
        return
    results = pd.DataFrame(records)
    base = pd.read_csv(HERE.parent/"e543"/"live.csv").query("seed==@seed and gain=='full'").set_index(["stage","world","end"]).sort_index()
    ref = results.query("method=='reference'").set_index(["stage","world","end"]).sort_index()
    np.testing.assert_allclose(ref[["saving","nh","do","mean_nh"]],base[["saving","nh","do","mean_nh"]],rtol=0,atol=1e-8)
    assert len(results)==40 and results[["saving","nh","do","mean_nh"]].notna().all().all()
    for name,table in (("metrics",results),("decisions",pd.DataFrame(logs)),("matched",pd.DataFrame(blocks))):
        table.to_csv(dst/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions","matched"):
            table = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                ref = table.rename(columns={"saving":"saving_pct"})
                policies.guard.six_conditions(ref).to_csv(HERE/"six_conditions.csv",index=False)
