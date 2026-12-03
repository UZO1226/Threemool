"""Rebuild the logged rows and counts independently and compare original checkpoints."""
import numpy as np
import pandas as pd
import torch
from support import ARMS,HERE,OUT,TABLES,old,allowed_days

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    _,raw = old.load_development(None)
    starts = list(range(1,92,4))
    assert len(starts)==23 and len(set(t+i for t in starts for i in range(4)))==92
    sd = pd.read_csv(TABLES/'seeds.csv').set_index(['seed','eps','comparator'])
    ct = pd.read_csv(TABLES/'overlap.csv').set_index(['seed','eps','comparator','state'])
    mm = pd.read_csv(TABLES/'marginal.csv').set_index(['seed','eps','arm'])
    assert (len(sd),len(ct),len(mm))==(48,96,96)
    assert all(t.index.is_unique for t in [sd,ct,mm])
    for s in range(8):
        with np.load(OUT/f'seed_{s}.npz') as z:
            p,record,nh = z['proposals'],z['record'],z['nh4']
            np.testing.assert_equal(z['arms'],ARMS)
            np.testing.assert_equal(z['days'],days)
            np.testing.assert_equal(z['starts'],starts)
        for d,day in enumerate(days):
            a = raw[day]['air']
            np.testing.assert_allclose(a[1:93],record[d].ravel(),rtol=0,atol=0)
            np.testing.assert_allclose(a[:92],p[3,d].ravel(),rtol=0,atol=0)
            np.testing.assert_equal(nh[d],raw[day]['state'][starts,0])
        # Independently construct the 13 measured input columns for every decision.
        t = np.arange(1,93)
        obs = []
        for day in days:
            v = raw[day]; state = v['state'].astype(np.float32)
            ex = v['exo'][t]
            obs.append(np.column_stack([state[t],ex[:,0]/1000,ex[:,1]/10,ex[:,2:4],ex[:,4]/50,v['air'][t-1]/9000,
                                        state[t,0]-state[t-1,0],state[t,0]-state[np.maximum(0,t-4),0]]).astype(np.float32))
        for i,arm in enumerate(ARMS[:3]):
            agent = old.load('full' if i==2 else arm,s)
            norm = agent._t(agent.obs_normalizer(np.vstack(obs)))
            mu = agent.prior_action(norm) if i==2 else agent.dist(norm).mean
            direct = 4500*(1+mu.clamp(-1,1).cpu().numpy().astype(float).reshape(33,23,4))
            np.testing.assert_allclose(p[i],direct,rtol=0,atol=.03)
        for eps in (225,450,900):
            near = (abs(p-record)<=eps)
            for i,arm in enumerate(ARMS):
                np.testing.assert_equal(mm.loc[s,eps,arm].values,[near[i].sum(),33*92,near[i].all(-1).sum(),33*23])
            for i in (1,2):
                gates = []
                for risk in ('normal','above'):
                    # Collect actual (date, start) keys individually without mask aggregation.
                    eligible,sep,left,right = [],[],[],[]
                    for d,day in enumerate(days):
                        for j,t0 in enumerate(starts):
                            if (nh[d,j]>4)!=(risk=='above'):
                                continue
                            key = day,t0
                            eligible.append(key)
                            if not any(abs(p[0,d,j]-p[i,d,j])>2*eps):
                                continue
                            sep.append(key)
                            if all(near[0,d,j]): left.append(key)
                            if all(near[i,d,j]): right.append(key)
                    assert not set(left)&set(right)
                    def dates(arr):
                        return len({d for d,t in arr})
                    counts = [len(eligible),dates(eligible),len(sep),dates(sep),len(left),len(right),dates(left),dates(right)]
                    np.testing.assert_equal(ct.loc[s,eps,ARMS[i],risk].values,counts)
                    gates.append(min(counts[-2:])>=5)
                np.testing.assert_equal(sd.loc[s,eps,ARMS[i]].values,[*gates,all(gates)])
    print("Verified 759 unique logged hours, 3036 decisions, three checkpoint outputs at every included timestamp and seed, 96 overlap cells, 96 marginal cells and 48 gate rows.")

if __name__=='__main__':
    main()
