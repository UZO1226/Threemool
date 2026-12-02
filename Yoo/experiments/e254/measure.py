"""Paired comparison against the archived e252 frozen encoder on the same days."""
import json
import sys
import joblib
import numpy as np
import pandas as pd

from flow_cost import ARMS, HERE, OUT, ROOT, T, evaluation as E

WORLDS = ('raw', 'refit')
MODES = ('greedy', 'sampled')
COLS = T.rules.COLS


def score(seed, world):
    dest = OUT/f'seed{seed}'
    target = dest/f'dev_{world}.npz'
    if target.exists():
        return
    _, days, env, floor = T.base.world(world)
    E.reuse_identical_predictions(env)
    eps = [(d,m) for d in days for m in range(5)]
    arms = [*ARMS, 'overall'] if seed == 0 else list(ARMS)
    specs = [(arm,mode) for arm in arms for mode in MODES]
    agents = []
    for arm in arms:
        agent = T.new('frozen', seed)
        path = T.OUT/f'seed{seed}/frozen' if arm=='overall' else dest/arm
        agent.load(path/'240')
        agents.extend([agent,agent])
    model = joblib.load(ROOT/'e225/feedback.joblib')
    arrays = []
    for draw in E.DRAWS:
        noise = T.p.timing.block_noise(draw,len(days)).repeat(5,axis=0)
        u = np.random.default_rng(3000000+draw).random((7,len(eps)))
        _, traces = T.rollout(agents,env,model,floor,eps,u,[m=='sampled' for _,m in specs],noise=noise)
        arrays.append(np.stack([T.base.metrics(h) for h in traces]))
    metrics = np.stack(arrays)
    assert np.isfinite(metrics).all()
    with np.load(T.OUT/f'seed{seed}/dev_{world}.npz') as old:
        day,member=map(np.array,zip(*eps))
        np.testing.assert_array_equal(day,old['day'])
        np.testing.assert_array_equal(member,old['member'])
        np.testing.assert_array_equal(E.DRAWS,old['draws'])
        if seed==0:
            np.testing.assert_allclose(metrics[:,-2:],old['metrics'][:,old['arm']=='frozen'],rtol=0,atol=1e-7)
    tmp=target.with_suffix('.part.npz')
    np.savez_compressed(tmp, metrics=metrics[:,:6], day=day, member=member, draws=E.DRAWS,
                        arm=[a for a,_ in specs[:6]], mode=[m for _,m in specs[:6]])
    tmp.replace(target)
    print(seed, world, 'verified', flush=True)


def training_summary():
    """Pool the last 60 updates by eligible episodes within each seed."""
    rows = []
    for seed in range(16):
        log = np.load(OUT/f'seed{seed}/complete.npz')['log'][-60:]
        original = np.load(T.OUT/f'seed{seed}/complete.npz')['log'][-60:, 1]
        for i, arm in enumerate(ARMS):
            values = log[:, i]
            rows.append(dict(seed=seed, arm=arm, eligible_episodes=int(values[:,5].sum()),
                             conditional_nh=float(values[:,0].sum()*32/values[:,5].sum()),
                             all_nh=float(values[:,4].mean()), saving_m3=float(values[:,1].mean()),
                             mean_lambda=float(values[:,2].mean()), sd_lambda=float(values[:,2].std())))
        rows.append(dict(seed=seed, arm='overall', eligible_episodes=60*32,
                         conditional_nh=float(original[:,0].mean()), all_nh=float(original[:,0].mean()),
                         saving_m3=float(original[:,1].mean()), mean_lambda=float(original[:,2].mean()),
                         sd_lambda=float(original[:,2].std())))
    pd.DataFrame(rows).to_csv(HERE/'training_summary.csv',index=False)


def report():
    training_summary()
    rows=[]
    for world in WORLDS:
        for seed in range(16):
            cond='dev_'+world
            with np.load(OUT/f'seed{seed}/{cond}.npz') as new, np.load(T.OUT/f'seed{seed}/{cond}.npz') as old:
                for k in ('day','member','draws'):
                    np.testing.assert_array_equal(new[k],old[k])
                neutral=np.stack([E.reference(cond,d,new['day'][::5])[0] for d in E.DRAWS])
                for source in (old,new):
                    for i,(arm,mode) in enumerate(zip(source['arm'],source['mode'])):
                        if source is old and arm!='frozen':
                            continue
                        arm='overall' if source is old else arm
                        v=T.rules.relative(source['metrics'][:,i],neutral).mean((0,1))
                        rows.append(dict(world=world,seed=seed,arm=arm,mode=mode,
                                    **dict(zip(COLS,v)),passed=bool(T.rules.physical(v))))
    scores=pd.DataFrame(rows)
    assert len(scores)==256 and not scores.duplicated(['world','seed','arm','mode']).any()
    scores.to_csv(HERE/'scores.csv',index=False)
    idx=np.random.default_rng(254).integers(16,size=(10000,16))
    contrasts=[]
    summary=[]
    for (world,mode),group in scores.groupby(['world','mode']):
        table={a:g.set_index('seed').sort_index() for a,g in group.groupby('arm')}
        for arm,control in [('low','overall'),('low','random'),('random','overall'),('high','overall')]:
            delta=(table[arm][COLS]-table[control][COLS]).to_numpy()
            ci=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
            for j,col in enumerate(COLS):
                contrasts.append(dict(world=world,mode=mode,arm=arm,control=control,metric=col,
                                mean=delta[:,j].mean(),lower=ci[0,j],upper=ci[1,j]))
        for arm,g in table.items():
            stable=(g.nh_min<=table['overall'].nh_min)&(g.do_min<=table['overall'].do_min)
            summary.append(dict(world=world,mode=mode,arm=arm,**g[COLS].mean().to_dict(),
                           passes=int(g.passed.sum()),passes_no_time_increase=int((g.passed&stable).sum())))
    dif=pd.DataFrame(contrasts)
    agg=pd.DataFrame(summary)
    dif.to_csv(HERE/'contrasts.csv',index=False)
    agg.to_csv(HERE/'summary.csv',index=False)
    primary=dif.query("world=='raw' and mode=='greedy'").set_index(['arm','control','metric'])
    nh=primary.loc[('low','overall','nh')]
    durations=primary.loc[[('low','overall','do_min'),('low','overall','nh_min')]]
    g=agg.query("world=='raw' and mode=='greedy' and arm=='low'").iloc[0]
    result=dict(nh_effect=bool(nh['mean']<=-.05 and nh.upper<0),
                low_specific=bool(primary.loc[('low','random','nh'),'upper']<0),
                high_also_reduces=bool(primary.loc[('high','overall','nh'),'mean']<=-.05),
                confirmed_time_increase=bool((durations.lower>0).any()),
                both_time_upper_nonpositive=bool((durations.upper<=0).all()),
                mean_saving_at_least_one=bool(g.save_pct>=1),individual_passes=int(g.passes_no_time_increase))
    result['operating_gate']=bool(result['both_time_upper_nonpositive'] and result['mean_saving_at_least_one']
                                  and result['individual_passes']>=4)
    (OUT/'verdict.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    if sys.argv[1]=='report':
        report()
    else:
        score(int(sys.argv[1]),sys.argv[2])
