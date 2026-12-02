"""Vote with only the proposed aeration actions that have arrived at the current clock."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e310"))
from inspection import TriggerResponse, eligible_days, encode as encode_member, inspect, replay as replay_member

METHODS = ("cumulative", "same_clock", "representative", "all_days")


def fit(history, windows, dates, stage):
    weeks = np.arange(len(windows)) // 7
    masks, inverse = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)

    @lru_cache(maxsize=None)
    def train(allowed):
        valid = np.isin(weeks, allowed)
        return inspect(windows[valid], history["cost"][:, valid], history["volume"][:, valid])["joint_inspection"]

    out = {m: [None] * len(dates) for m in METHODS}
    for i, keep in enumerate(masks):
        allowed = tuple(np.unique(weeks[keep]))
        members = tuple(train(tuple(w for w in allowed if w != omit)) for omit in allowed)
        x = windows[keep]
        proposals = np.stack([replay_member([r]*len(x), "load", x)[::5] for r in members])
        agreement = (proposals[:, None] == proposals[None, :]).sum(axis=(1,2))
        choices = {"cumulative": members, "same_clock": members,
                   "representative": (members[agreement.argmax()],), "all_days": (train(allowed),)}
        for name, group in choices.items():
            for j in np.flatnonzero(inverse == i):
                out[name][j] = group
    return out


class Committee:
    def __init__(self, groups, mode):
        self.mode = mode
        self.members = [TriggerResponse(rules, "load") for rules in zip(*groups, strict=True)]
        self.codes = np.zeros(len(groups), dtype=int)
        self.count = np.zeros((len(groups), 3), dtype=int)
        self.received = self.members[0].received

    def __call__(self, obs, step):
        ballots = np.stack([member(obs, step)[::5] for member in self.members])
        current = np.stack([(ballots == k).sum(axis=0) for k in (1, 2, 3)], axis=1)
        self.count += current
        counts = current if self.mode == "same_clock" else self.count
        vote = (self.codes == 0) & (counts.sum(axis=1) * 2 > len(self.members))
        action = np.where(vote, 1 + counts.argmax(axis=1), 0)
        self.codes[vote] = 3 * (step // 12) + action[vote]
        return np.repeat(action, 5)


def decide(codes, mode):
    """Independent check using the strict-majority order statistic or each slot separately."""
    n = len(codes)
    active = np.asarray(codes)[np.asarray(codes)>0]
    if 2 * len(active) <= n:
        return 0
    clocks, profiles = np.divmod(active-1, 3)
    if mode == "same_clock":
        eligible = np.flatnonzero(2 * np.bincount(clocks, minlength=7) > n)
        if not len(eligible):
            return 0
        when = eligible[0]
        used = profiles[clocks == when]
    else:
        when = np.sort(clocks)[n//2]
        used = profiles[clocks <= when]
    return 3 * when + np.bincount(used, minlength=3).argmax() + 1


def replay(groups, mode, windows):
    proposals = [replay_member(rules, "load", windows)[::5] for rules in zip(*groups, strict=True)]
    return np.repeat([decide(codes, mode) for codes in np.array(proposals).T], 5)


def encode(members):
    return np.concatenate([encode_member(rule) for rule in members])
