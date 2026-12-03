"""Review checks of tied scores, fit dispersion and burden per saved cubic metre."""
import numpy as np
from report import FITS, OUT, stats, TOL

def main():
    levels, scores, effects = [], [], []
    for fit in FITS:
        with np.load(OUT/f"fit_{fit}.npz") as data:
            days = data["day"]
            levels.append(data["state"][:,:,0].reshape(6,27,5))
            scores.append(data["score"].reshape(6,27,5,3))
            effects.append(data["effect"].reshape(6,27,5,4))
    level = np.stack(levels)
    score = np.concatenate([np.stack(scores),level[...,None]],axis=-1)
    air, burden = np.moveaxis(np.stack(effects),-1,0)[:2]
    floor = level==0
    print("floor count, zero trend, air increased",floor.sum(),(score[...,2][floor]==0).sum(),(air[floor]>0).sum())
    l,r = np.triu_indices(len(days),1)
    w = stats.weights(days)
    weight = w[:,l]*w[:,r]
    dx = score[:,:,l]-score[:,:,r]
    ratio = np.divide(burden,-air,out=np.zeros_like(burden),where=air<0)
    for label,mask,y in [("floor",floor,burden),("per_m3",floor&(air<0),ratio),
                         ("nonfloor",~floor,burden),("all",np.ones_like(floor),burden)]:
        dy = y[:,:,l]-y[:,:,r]
        valid = mask[:,:,l]&mask[:,:,r]&(abs(dy)>TOL)
        tied = abs(dx)<=TOL
        credit = np.where(tied,.5,np.sign(dx)==np.sign(dy[...,None]))*valid[...,None]
        count = valid.sum((0,1,3))
        rates = (weight @ credit.sum((0,1,3)))/(weight @ count)[:,None]
        print(label,"pairs",count.sum(),"F,H,trend,N",*[stats.summary(v)[:3] for v in rates.T],
              "F-N",stats.summary(rates[:,0]-rates[:,3])[:3])
        if label=="floor":
            print("tied pairs", (valid[...,None]&tied).sum((0,1,2,3)))
            print("fit rates", credit[...,0].sum((1,2,3))/valid.sum((1,2,3)))
            print("stage counts",valid.sum((0,2,3)),"stage rates",credit[...,0].sum((0,2,3))/valid.sum((0,2,3)))
            for sub in (floor,~floor):
                print("burden mean and sd",burden[sub].mean(),burden[sub].std())

if __name__=="__main__":
    main()
