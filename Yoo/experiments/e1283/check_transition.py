"""Check corrected transitions at interior dates using sklearn's tree predictions."""
import numpy as np
from replay import base, root, out


def main(world):
    # Load the archived record only for selected days through the existing reader.
    _,records=base.experiment.load_development(None)
    engine=base.experiment.fast.Dynamics(base.experiment.WORLDS[world])
    with np.load(out/f'{world}.npz') as z:
        days,states,flows,residuals,scales=(z[k] for k in ('days','states','flow','residual','scales'))
    for day_index,member,t in [(0,0,0),(12,3,37),(29,1,72),(44,4,94)]:
        day=records[days[day_index]]
        factual_flow=day['air'][:,None]*day['frac']
        prev=day['zone'][0] if t==0 else factual_flow[t-1]
        def predicted(state,flow,previous):
            return engine.step(state[None],day['exo'][t:t+1],flow[None],previous[None],np.array([member]))[0]
        factual=predicted(day['state'][t],factual_flow[t],prev)
        residual=day['state'][t+1]-factual
        np.testing.assert_allclose(residual,residuals[5*day_index+member,t],atol=1e-10,rtol=0)
        for i,alpha in enumerate(scales):
            for j in range(2):
                flow=flows[i,j,day_index,member]
                state=states[i,j,day_index,member]
                now=state[t-1] if t else day['state'][0]
                prev=flow[t-1]*day['frac'][t-1] if t else day['zone'][0]
                expected=np.maximum(0,predicted(now,flow[t]*day['frac'][t],prev)+alpha*residual)
                np.testing.assert_allclose(state[t],expected,atol=1e-9,rtol=0)
    print(world,'24 policy transitions matched direct estimator outputs and raw measured innovations')


if __name__=='__main__':
    for world in ('v11','past148'):
        main(world)
