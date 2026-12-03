"""Verify the frozen feasibility scores and replay the ranked decisions by actual plant path."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e632 import verify as physical
from e629 import joint
from e264 import head

plant = physical.plant


def load_agent(root,seed):
    c = head.park.choices
    c.base.DeviceConfig().select_device(-1)
    folder = root/"e139/main/prefix108"
    agent = c.trial.factory("fcsrl",seed,folder/"prepared",c.base.common.config(66))
    agent.load(folder/f"fcsrl/seed_{seed}/model_final")
    return agent


@torch.no_grad()
def verify_scores(agent,tree):
    # Decode the categorical head directly from logits in the stored action's units.
    from feedback_gate import pi
    sensors,actions = tree["sensors"],tree["actions"]
    live = np.isfinite(actions[...,0])
    obs = sensors[live].astype(np.float32)
    zs = agent.encoder.zs(agent._t(agent.obs_normalizer(obs)))
    for k in (0,1):
        act = agent._t(pi.old.air_to_action(actions[...,k][live])[:,None])
        logits = agent.feasi_head(agent.encoder.zsa(zs,act)).cpu().numpy().astype(float)
        p = np.exp(logits-logits.max(axis=1,keepdims=True))
        mean = (p/p.sum(axis=1,keepdims=True))@np.linspace(agent.bucket_low,agent.bucket_high,agent.n_buckets)
        decoded = np.sign(mean)*np.expm1(abs(mean))
        np.testing.assert_allclose(decoded,actions[...,2+k][live],rtol=3e-5,atol=2e-6)
    return 2*len(obs)


def run(root):
    torch.set_num_threads(1)
    decisions = pd.read_csv(HERE/"decisions.csv").groupby(joint.KEY)
    rules = pd.read_csv(HERE/"rules.csv",float_precision="round_trip").groupby(["method","cutoff"])
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(joint.KEY+["method","end"])
    sensors = pd.read_csv(plant.part.late.HERE/"decisions.csv").query("method=='after'").groupby(plant.KEY)
    offers = pd.read_csv(plant.HERE/"decisions.csv").query("method=='table'").groupby(plant.KEY)
    agents = {}
    checked = 0
    samples = []
    field_names = [*joint.FIELDS,"gap","risk","risk_per_unit"]
    for key,case in physical.cases(root):
        seed,stage,world = key
        index,children,read,allowed,reverse,base,delta,_ = case
        if seed not in agents:
            agents[seed] = load_agent(root,seed)
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as tree:
            checked += verify_scores(agents[seed],tree)
            actions = tree["actions"]
        (_,_,routes,_,_),_,_ = plant.scalar_case(root,*key)
        program = sensors.get_group(key).set_index(plant.ID).reindex(index).program.fillna(0).to_numpy(int)
        label = offers.get_group(key).set_index(plant.ID).reindex(index)[plant.AC].fillna(0).to_numpy(int)
        rr = np.arange(len(index))
        masks = routes[27+plant.part.late.options(program),rr[:,None]][rr[:,None],label]
        extended = np.zeros((*read.shape[:-1],6))
        extended[...,:3] = read
        for j in range(3):
            width = 2**(j+1)
            lo,hi,low_score,high_score,_ = actions[width-1+(masks%width),rr[:,None]].transpose(2,0,1)
            gap = np.where(allowed[:,j],hi-lo,0)
            gain = np.where(allowed[:,j],low_score-high_score,0)
            extended[:,j,:,3] = gap
            extended[:,j,:,4] = gain
            extended[:,j,:,5] = np.divide(gain,gap/9000,out=np.zeros_like(gain),where=gap>0)
            if stage=="fit":
                for r,day in enumerate(index.get_level_values("day")):
                    # Distinct actual flow histories can share bit encodings when an earlier flow is forced.
                    # Resolve the codes by the underlying first four branch supplies.
                    seen = set()
                    for a in np.flatnonzero(allowed[r,j]):
                        mask = masks[r,a]
                        prefix = tuple(actions[(1<<s)-1+mask%(1<<s),r,(mask>>s)&1] for s in range(j+1))
                        if prefix not in seen:
                            samples.append((day,j,*extended[r,j,a]))
                            seen.add(prefix)
        for method,g in decisions.get_group(key).groupby("method"):
            frame = g.set_index(plant.ID).loc[index].reset_index()
            for cutoff,rows in frame.groupby("cutoff").indices.items():
                seq = rules.get_group((method,cutoff)).sort_values("slot")
                rank = np.zeros(len(rows),int)
                leaf = np.zeros_like(rank)
                for j,rule in enumerate(seq.itertuples()):
                    bit = rule.above if rule.field=="constant" else (
                        (extended[rows,j,rank,field_names.index(rule.field)]>rule.threshold)==rule.above)
                    flip = allowed[rows,j,rank] & (bit ^ (reverse[rows,j,rank] if j and rule.days>=2 else False))
                    rank = children[rows,j,rank,flip.astype(int)]
                    leaf = 2*leaf+flip
                np.testing.assert_array_equal(frame.iloc[rows].leaf,leaf)
                np.testing.assert_array_equal(frame.iloc[rows]["rank"],rank)
            raw = delta[rr,frame["rank"]].mean(axis=0)
            for j,end in enumerate(joint.ENDS):
                saving = -100*raw[j,0]/base[:,j,0].mean()
                rec = metrics.loc[(*key,method,end)]
                np.testing.assert_allclose(rec[[*plant.COLS,"saving"]].to_numpy(float),np.r_[raw[j],saving],rtol=0,atol=1e-8)
                assert rec.half == (saving>=.5-1e-9 and (raw[j,1:]<=joint.LIMIT[1:]+1e-9).all())
    sample = pd.DataFrame(samples,columns=["day","slot",*field_names])
    for (_,cutoff),group in rules:
        donors = sample[pd.to_datetime(sample.day)+pd.Timedelta(days=1)<pd.Timestamp(cutoff)]
        for row in group.itertuples():
            if row.field!="constant":
                median = donors.loc[donors.slot==(row.slot-45)//15,row.field].median()
                np.testing.assert_allclose(median,row.threshold,atol=1e-9,rtol=1e-12)
    print(f"Verified {checked} frozen head scores, 4,800 decisions and 160 endpoints")


if __name__=="__main__":
    run(Path(sys.argv[1]))
