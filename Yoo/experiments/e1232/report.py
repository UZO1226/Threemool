"""Evaluate the preregistered imitation and closed-loop criteria separately."""
from itertools import product
import numpy as np
import pandas as pd
from distill import ARMS,HERE,OUT

def levels(v):
    return np.array([v[:,:,0].sum(1).mean()/4,(v[:,:,1]>4).sum(1).mean()*15,
                     (v[:,:,2]>2).sum(1).mean()*15])

def run():
    rows = []
    gates = []
    for world,group in product(['v11','past148'],['even','odd']):
        with np.load(OUT/f'{world}_{group}.npz') as z:
            teacher = z['teacher']
            loss = np.abs(z['predictions']-teacher[:,:,0]).mean((1,2))
            member = np.abs(z['member_proposal']-teacher[:,:,0]).mean()
            base = levels(teacher)
            for i,(arm,paths) in enumerate(zip(ARMS,z['values'],strict=True)):
                outcome = levels(paths)
                delta = outcome-base
                pct = 100*delta[0]/base[0]
                rows.append([world,group,arm,loss[i],member,*base,*outcome,pct,*delta[1:]])
                if arm=='learned':
                    gates.append([world,group,loss[i]<min(loss[:2]),(delta<=0).all(),pct<=-1 and (delta[1:]<=0).all()])
    scores = pd.DataFrame(rows,columns='world group arm mae member_mae teacher_air teacher_nh teacher_do air nh do air_pct nh_delta do_delta'.split())
    scores.to_csv(HERE/'scores.csv',index=False)
    verdict = pd.DataFrame(gates,columns='world group better_mae preserves saves_joint'.split())
    verdict.to_csv(HERE/'gates.csv',index=False)
    print(scores.round(2).to_string(index=False))
    print(verdict.to_string(index=False))

if __name__=='__main__':
    run()
