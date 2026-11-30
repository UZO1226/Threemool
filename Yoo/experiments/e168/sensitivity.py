"""Post-review sensitivity checks using the original set of 35 observed pairs."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from match import OUT, e165

origins=pd.read_csv(OUT/"origins.csv").set_index("step")
pairs=pd.read_csv(OUT/"pairs.csv").query("analysis=='current'")
a,b=(origins.loc[pairs[k]].reset_index(drop=True) for k in ["step_a","step_b"])
delta=a.y-b.y
features=["nh4","d15","prev_air"]
reg=LinearRegression().fit(a[features]-b[features],delta)
stable=origins[origins.change.abs()<=100]
x=features+["d60"]
analog=LinearRegression().fit(stable[x],stable.y)
print("linear paired intercept",reg.intercept_,"stable residual contrast",(delta-analog.predict(a[x])+analog.predict(b[x])).mean())
frame,exo=e165.inputs()
states=frame[e165.STATE].to_numpy(float)
zones=frame[e165.ZONES].to_numpy(float)
i=pairs.step_a.to_numpy()
baseline=zones[i-1].sum(axis=1)
result=pd.DataFrame(dict(step=i,air_difference=zones[i[:,None]+np.arange(4)].sum(axis=2).mean(axis=1)-baseline))
for key,path in [("prefix108",e165.checked(108,"surrogate.pkl")),("v11",e165.ROOT/"e50/prepared/surrogate.pkl")]:
    model=e165.Dynamics(path)
    actual=e165.paths(model,states,exo,zones,i,True)[:,:,-1,0].mean(axis=1)
    ends=[]
    for member in range(5):
        current=states[i].copy()
        prev=zones[i-1]
        for h in range(4):
            recorded=zones[i+h]
            fixed=recorded/recorded.sum(axis=1,keepdims=True)*baseline[:,None]
            current=model.step(current,exo[i+h],fixed,prev,np.full(len(i),member))
            prev=fixed
        ends.append(current[:,0])
    result[key]=actual-np.mean(ends,axis=0)
result.to_csv(OUT/"model_air_only.csv", index=False)
print(result.drop(columns="step").mean())
