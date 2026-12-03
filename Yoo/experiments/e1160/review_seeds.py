"""점수가 같은 27개 날짜에서 재표집 난수만 바꿔 원래 문턱 선택을 재계산한다."""
from pathlib import Path

import numpy as np
import pandas as pd

from transfer import ARMS, Q, ROOT, stats, choose

HERE = Path(__file__).resolve().parent


def block_upper(daily_delta, offsets, seed, repeats):
    span = int(offsets[-1])+1
    starts = np.random.default_rng(seed).integers(span,size=(repeats,(span+3)//4))
    days = ((starts[:,:,None]+np.arange(4))%span).reshape(repeats,-1)[:,:span]
    weights = np.zeros((repeats,span),dtype=int)
    np.add.at(weights,(np.arange(repeats)[:,None],days),1)
    weights = weights[:,offsets]
    sample = np.tensordot(weights/weights.sum(axis=1,keepdims=True),daily_delta,axes=(1,2))
    return np.quantile(sample,.95,axis=0)


def main():
    with np.load(ROOT/'e1160/calibration.npz') as z:
        daily = z['daily']
        day = z['day'].astype('datetime64[D]')
    offsets = (day-day[0]).astype(int)
    risks = (daily-daily[:,:1])[...,1:]
    rows=[]
    for seed,repeats in [*((i,399) for i in range(500)),(1121,399),(1121,3999)]:
        upper=block_upper(risks,offsets,seed,repeats)
        for i,arm in enumerate(ARMS):
            gate=choose(np.all(upper[i] <= stats.LIMIT+1e-12,axis=1))
            rows.append([seed,repeats,arm,Q[gate],*upper[i,1]])
    df=pd.DataFrame(rows,columns=['seed','draws','arm','chosen_q','nh_upper','nh_min_upper','do_min_upper'])
    df.to_csv(HERE/'review_seeds.csv',index=False)
    print(df[df.seed<500].groupby(['arm','chosen_q']).size())
    print(df[df.seed==1121].to_string(index=False))
    for i,arm in enumerate(ARMS):
        x=risks[i,1,:,-1]
        print(arm,'mean',x.mean(),'positive days',(x>1e-12).sum(),'top3',sorted(x)[-3:])


if __name__=='__main__':
    main()
