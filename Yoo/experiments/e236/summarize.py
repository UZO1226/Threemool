"""Compare policies inside the registered NH4 range and count multi-metric dominance."""
import numpy as np
import pandas as pd

from rules import HERE, OUT, RULES, base
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("e234_summary", HERE.parent / "e234/summarize.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
COLS = ["save", "nh", "nh_time", "do_time"]


def physical(values):
    return ((values[..., 0] >= 1) & (values[..., 1] <= .05) &
            (values[..., 2] <= previous.NH_TIME+1e-12) & (values[..., 3] <= previous.DO_TIME+1e-12))


def main():
    comparison, rules, repeats = [], [], []
    for world in ("raw", "refit"):
        split = "dev_" + world
        ref, eps = previous.neutral(split)
        with np.load(OUT / f"{world}_neutral.npz") as z:
            neutral_air = z["trace"][0, :, :, 0]
        for name in RULES:
            with np.load(OUT / f"{world}_{name}.npz") as z:
                assert [d for d, _ in eps] == z["day"].tolist()
                h, quantiles = z["trace"], z["quantiles"]
            values = np.stack([previous.metrics(draw) for draw in h])
            draws = previous.score(values, ref)
            pert = draws[1:]
            avg = pert.mean(0)
            cut = np.maximum(neutral_air-h[1:,:,:,0], 0.)
            low = h[1:,:,:,0] < quantiles[1]
            thin_share = (cut*low).sum()/cut.sum() if cut.sum() > 0 else np.nan
            rules.append(dict(world=world, rule=name, **dict(zip(COLS,avg)), pass_mean=bool(physical(avg)),
                              pass_draws=int(physical(pert).sum()), q01=quantiles[0], q05=quantiles[1],
                              below_q01=(h[1:,:,:,0]<quantiles[0]).mean(), below_q05=low.mean(),
                              cut_share_below_q05=thin_share))
            for draw, vector in enumerate(draws, -1):
                repeats.append(dict(world=world, rule=name, draw=draw, **dict(zip(COLS,vector))))
        g = pd.DataFrame(rules).query("world == @world")
        g = g[g.rule.str.startswith("low")]
        points = g.groupby("nh", as_index=False).save.max().sort_values("nh")
        for arm in ("ppo", "frozen", "full"):
            for seed in range(8,16):
                with np.load(base.ROOT / "e234/main_eval" / arm / f"seed{seed}" / f"{split}.npz") as z:
                    assert list(zip(z["day"], z["member"])) == eps
                    v = previous.score(z["metrics"][1:], ref).mean(0)
                above = np.interp(v[1], points.nh, points.save, left=np.nan, right=np.nan)
                position = "outside" if np.isnan(above) else ("above" if v[0] > above else "at_or_below")
                dominated = g[(g.save>v[0]) & (g.nh<=v[1]) & (g.nh_time<=v[2]) & (g.do_time<=v[3])]
                comparison.append(dict(world=world,arm=arm,seed=seed,**dict(zip(COLS,v)),
                                       line_save=above,delta=v[0]-above,position=position,
                                       dominant_rules=" ".join(dominated.rule),dominated=not dominated.empty))
    pd.DataFrame(comparison).to_csv(HERE/"policies.csv",index=False)
    pd.DataFrame(rules).to_csv(HERE/"rules.csv",index=False)
    pd.DataFrame(repeats).to_csv(OUT/"draws.csv",index=False)


if __name__ == "__main__":
    main()
