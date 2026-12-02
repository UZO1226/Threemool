"""Compare both executable flows at the second transition, followed by an hour-long permission."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e406"))
import branch as earlier

model = earlier.model
PROJECT = "e407_staged_permissions"
FRONT = ("cut","off","both","raise")


def trajectories(root,seed):
    study = model.pi.HistoricalStudy(seed,root/PROJECT)
    for stage,world in product(("fit","check"),model.pi.WORLDS):
        day,member,codes,_ = model.mag.observed.directions.load(root,seed,stage,world)
        dest = study.out/stage/world/"raise.npz"
        if dest.exists():
            continue
        rows = np.flatnonzero(codes)
        start = np.where(codes,6*((codes-1)//3)+12,120)
        t2 = start[rows]+1
        with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as f:
            old = f["paths"]
            for k,v in (("day",day),("member",member),("code",codes)):
                np.testing.assert_array_equal(f[k],v)
        with np.load(root/model.PROJECT/f"s{seed}"/(stage+"_"+world+".npz")) as f:
            delta = f["delta"]
        with np.load(root/earlier.PROJECT/f"s{seed}"/stage/world/"branches.npz") as f:
            negative = f["paths"]
        base_flow = old[0,rows,t2,0]
        target = base_flow+np.maximum(delta[rows],0.)
        np.testing.assert_array_equal(negative[0,rows,t2,0],base_flow+np.minimum(delta[rows],0.))
        new = []
        for j,arm in enumerate(model.mag.IDS):
            same = np.ones(len(codes),bool)
            same[rows] = old[arm,rows,t2,0]==target
            if same.all():
                path = old[arm]
            else:
                def switch(t,obs,log,base,goal,candidate,accepted):
                    mode = np.where(t==start,1,np.where(t==start+1,2,arm))
                    enabled = (((mode&1)>0)&(candidate<base)) | (((mode&2)>0)&(candidate>base))
                    return (start<=t)&(t<start+6)&enabled
                path,_ = model.pi.simulate(study,world,study.dates[stage],codes,"both",initial_pulse=False,recovery_switch=switch)
            np.testing.assert_array_equal(path[rows,t2,0],target)
            np.testing.assert_array_equal(path[same],old[arm,same])
            np.testing.assert_array_equal(path[delta==0],negative[j,delta==0])
            before = np.arange(120)<=start[:,None]
            np.testing.assert_array_equal(path[before],negative[j][before])
            if new:
                common = np.arange(120)<=start[:,None]+1
                np.testing.assert_array_equal(path[common],new[0][common])
            new.append(path)
        dest.parent.mkdir(parents=True,exist_ok=True)
        model.pi.publish(dest,day=day,member=member,code=codes,paths=np.stack(new))
        print(seed,stage,world,"verified",flush=True)


def load_choices(root,seed,stage,world):
    day,member,code,arms = model.mag.observed.directions.load(root,seed,stage,world)
    paths = []
    for project,name in ((earlier.PROJECT,"branches"),(PROJECT,"raise")):
        with np.load(root/project/f"s{seed}"/stage/world/(name+".npz")) as f:
            paths.append(f["paths"])
            for k,v in (("day",day),("member",member),("code",code)):
                np.testing.assert_array_equal(f[k],v)
    a,b = paths
    with np.load(root/model.PROJECT/f"s{seed}"/(stage+"_"+world+".npz")) as f:
        sign = np.sign(f["delta"])
    commands = {"cut":a,"raise":b,"off":np.where((sign<0)[None,:,None,None],b,a),
                "both":np.where((sign>0)[None,:,None,None],b,a)}
    return day,member,code,arms["off"],commands


def summarize(root):
    bounds,witness,metrics,minima = [],[],[],[]
    previous = pd.read_csv(earlier.HERE/"bounds.csv").query("group=='paired'").set_index(["seed","stage"])
    single_stage = pd.read_csv(HERE.parent/"e396/minimum_changes.csv").query("menu=='stop_both'").set_index(["seed","stage"])
    for seed,stage in product(range(10,15),("fit","check")):
        all_cells = {}
        for world in model.pi.WORLDS:
            day,member,_,neutral,commands = load_choices(root,seed,stage,world)
            commands["adaptive"] = np.concatenate([commands[n] for n in FRONT])
            all_cells[world] = (day,member,neutral,commands)
        optima = []
        for front in (*FRONT,"adaptive"):
            cells = {w:(day,member,cmd[front],ref,model.capacity.contributions(cmd[front],ref))
                     for w,(day,member,ref,cmd) in all_cells.items()}
            model.capacity.evaluate(cells,"paired_member",dict(seed=seed,stage=stage,front=front),(bounds,witness,metrics,minima))
            row = bounds[-1]
            optima.append(row["exact"] if row["feasible"] else -np.inf)
            if front=="cut":
                baseline = previous.loc[seed,stage]
                assert row["feasible"]==baseline.feasible
                if baseline.feasible:
                    np.testing.assert_allclose(row["exact"],baseline.exact,atol=1e-7,rtol=0)
        assert max(optima[:-1])<=optima[-1]+1e-7
        if single_stage.loc[seed,stage].feasible:
            assert optima[-1]>=.5-1e-8
    for w in witness:
        w["actual_front"] = FRONT[w["action"]//3] if w["front"]=="adaptive" else w["front"]
        w["suffix"] = model.mag.MENU[w["action"]%3]
    df = pd.DataFrame(bounds)
    df.groupby(["front","seed"]).half.all().to_csv(HERE/"by_seed.csv")
    for name,table in (("bounds",df),("metrics",metrics),("witness",witness)):
        pd.DataFrame(table).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    arg=p.parse_args()
    if arg.seed is None:
        summarize(arg.root)
    else:
        trajectories(arg.root,arg.seed)
