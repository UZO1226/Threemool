"""Audit the outcome-based neighbor choice proposed after round 144."""
from pathlib import Path
import numpy as np
import pandas as pd
import importlib.util
spec=importlib.util.spec_from_file_location("transfer144",Path(__file__).with_name("evaluate.py"))
trans=importlib.util.module_from_spec(spec)
spec.loader.exec_module(trans)
BUDGETS,compare,delta,stats,ROOT=trans.BUDGETS,trans.compare,trans.delta,trans.stats,trans.ROOT
import bound

HERE=Path(__file__).resolve().parent
RAW=ROOT/"e1144"
def run():
    with np.load(RAW/"daily.npz") as z:
        days=z["day"];ctrl=z["controls"];policies=z["policies"]
    lib=[]
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1143/fit_{fit}.npz") as z:
            np.testing.assert_array_equal(z["day"],days)
            lib.append(z["metrics"].reshape(64,81,5,4).mean(2).transpose(1,0,2))
    lib=np.stack(lib)
    w=stats.weights(days)
    baseline=w@ctrl[:,0]
    ncurve=delta(np.einsum("bd,dqk->bqk",w,ctrl))
    rows=[]
    witness_dir=ROOT/"e1143/review_witnesses"
    witness_dir.mkdir(exist_ok=True)
    bound.RAW=witness_dir
    for bi,b in enumerate(BUDGETS):
        values=np.zeros((3,2,81,4))
        for direction,src in enumerate((np.arange(4),np.arange(4,8))):
            dst=np.setdiff1d(np.arange(8),src)
            s=lib[src].mean(0);v=lib[dst].mean(0)
            prof=s-s[:,:1]
            for fold,held in enumerate(np.array_split(np.arange(81),3)):
                with np.load(RAW/f"assignment_fold{fold}_direction{direction}_{b}.npz") as z:
                    tr=z["train"];teacher=z["teacher"]
                    np.testing.assert_array_equal(z["held"],held)
                X=(prof[:,:,:3]/(prof[tr,:,:3].std((0,1))+1e-12)).reshape(81,-1)
                rank=np.argsort(((X[held,None]-X[tr])**2).sum(-1),axis=1,kind="stable")
                for i,k in enumerate((1,5)):
                    p=teacher[rank[:,:k]].mean(1)
                    values[i,direction,held]=np.einsum("ds,dsk->dk",p,v[held])
            # The e143 transfer used the fixed e1139 control for the teacher.
            c=[]
            for j in src:
                with np.load(ROOT/f"e1139/train_{113101+j}.npz") as z:
                    t=z["trace"][(z["arm"]=="B")|(z["arm"]=="N")]
                    a,n,d=np.moveaxis(t,-1,0)
                    c.append(np.stack((a.sum(-1).mean(1)*.25,n.mean((1,2)),15*(n>4).sum(-1).mean(1),15*(d>2).sum(-1).mean(1)),-1))
            ref=compare(delta(np.mean(c,0)[None]),[b])[0]
            prof[...,0]*=-100/s[:,0,0].mean()
            bound.solve(prof,b,ref,f"cross{direction}")
            with np.load(witness_dir/f"witness_cross{direction}_{b}.npz") as z:
                p=np.zeros((81,64));p.flat[z["index"]]=z["weight"]
            values[2,direction]=np.einsum("ds,dsk->dk",p,v)
        gains={}
        day_values=dict(zip(("outcome1","outcome5","own_day"),values.mean(1)))
        day_values.update(nearest=policies[bi,0],unconditional=policies[bi,1])
        for name,val in day_values.items():
            actual=delta(np.stack((baseline,w@val),axis=1))[:,1]
            g=compare(ncurve,actual[:,0])-actual
            gains[name]=g
            for j,m in enumerate(("air_pct","nh","nh_minutes","do_minutes")):
                rows.append([b,name,m,*stats.summary(actual[:,0] if j==0 else g[:,j])])
        for a in ("outcome1","outcome5","nearest"):
            for j,m in enumerate(("nh","nh_minutes","do_minutes"),1):
                rows.append([b,"own_minus_"+a,m,*stats.summary(gains["own_day"][:,j]-gains[a][:,j])])
    df=pd.DataFrame(rows,columns=["budget","method","metric","point","lo","hi","valid"])
    df.to_csv(HERE/"neighbor_audit.csv",index=False)
    print(df.query("metric!='do_minutes' and method in ['outcome1','outcome5','own_day','own_minus_outcome5']").round(4).to_string(index=False))
if __name__=="__main__":
    run()
