"""Check reviewer claims on label counts, pair variability and the influential pair."""
from itertools import product
import numpy as np
from precision import OUT,MARGINS

with np.load(OUT/"placebo.npz") as z:
    y=z["metrics"]
    for p in ["early","late"]:
        pair=z[p+"_pairs"]
        a,b=y[pair[:,0]],y[pair[:,1]]
        gap=b-a
        for label,den in (("first",a[:,0]),("pair mean",(a[:,0]+b[:,0])/2),
                          ("period mean",np.full(len(a),np.mean([a[:,0],b[:,0]])))):
            air=100*gap[:,0]/den
            print(p,label,"second minus first",air.round(1),"sd population/sample",np.std(air),np.std(air,ddof=1))
        print("quality sd population/sample",gap[:,1:].std(0),gap[:,1:].std(0,ddof=1))
        diff=z[p+"_diff"]
        airpass=diff[:,0]>=1
        waterpass=(diff[:,1:]<=MARGINS[1:]).all(1)
        print("counts",len(diff),airpass.sum(),waterpass.sum(),(airpass&waterpass).sum(),
              "corr NH/DO",np.corrcoef(diff.T)[0,[1,3]])
        if p=="early":
            i=np.argmax(abs(gap[:,0]))
            others=np.delete(pair,i,axis=0)
            dist=[]
            for bits in product([0,1],repeat=len(others)):
                j=np.arange(len(others))
                a1=y[others[j,bits],0].sum()
                b1=y[others[j,1-np.array(bits)],0].sum()
                dist.append(100*(1-a1/b1))
            print("omitted",z["days"][pair[i]],"q95 air",np.quantile(dist,.95,method="inverted_cdf"))
