"""Post-review checks on threshold sensitivity and native policy differences."""
import numpy as np
from coverage import OUT, HERE
from daily_air import support
weights = support.stats.weights


def main():
    with np.load(OUT/"daily.npz") as z:
        daily, days = z["daily"], z["days"]
    for margin, saving in ((0, .01), (0, 0), (15, .01), (60, .01)):
        for m in range(2):
            n = np.zeros((2, 8, 2), int)
            for a in range(2):
                for seed in range(8):
                    both = daily[:, m, seed]
                    p, q = both[..., :16, :].mean(-2), both[..., 16:, :].mean(-2)
                    for s, base in enumerate(p[1-a]):
                        if any((x<=base).all() and (x<base).any() for x in p[1-a]):
                            continue
                        def good(x,y):
                            return (x[:,0] <= y[:,0]*(1-saving)).all() and (x[:,1:] <= y[:,1:]+margin).all()
                        ranks = [(max(x[:,0]/base[:,0]),i) for i,x in enumerate(p[a]) if good(x,base)]
                        if ranks:
                            _, index=min(ranks)
                            n[a,seed] += [1, int(good(q[a,index], q[1-a,s]))]
            print("margin/saving/mode",margin,saving,m,"selected/passed",n.sum(1).tolist(),
                  "wins", (n[0,:,1]>n[1,:,1]).sum(),(n[1,:,1]>n[0,:,1]).sum())
    native=daily[:,:,:,2]
    rng=np.random.default_rng(198)
    seeds=np.vstack([np.arange(8),rng.integers(8,size=(399,8))])
    estimates=[]
    for seed,w in zip(seeds,weights(days)):
        avg=np.einsum("amswdk,d->amwk",np.take(native,seed,axis=2),w)/8
        diff=avg[0]-avg[1]
        diff[:,:,0]*=100/avg[1,:,:,0]
        estimates.append(diff)
    print("native mode world metric air% NH4 DO",np.round(estimates[0],3))
    print("CI",np.round(np.percentile(estimates[1:],[2.5,97.5],axis=0),3))
    print("scale air",daily[:,0,:,:,0,:,0].mean((1,3)).round())
    print("monotone",np.all(np.diff(daily[...,0].mean(-1),axis=3)>0,axis=3).sum(),"/64")
    print("seed4 frozen0.8 off late",daily[1,0,4,0,:,16:,:].mean(1))
    air=native[:,0,:,0,:,0].mean(-1)
    print("v11 off native seed air gap %",100*(air[0]/air[1]-1))
if __name__=="__main__":
    main()
