"""Check proposal timestamps, ties, strict quorum and future-independent online execution."""
import numpy as np
from voting import Committee, decide, replay
from trigger_response import Response, Rule


def probe():
    def fixed(code, response=0):
        return Response(Rule(code), -1, 0., response, response)

    group = (fixed(1), fixed(4, 6), fixed(0), fixed(17), fixed(9))
    measured = np.ones((1, 7, 2), np.float32)
    for mode, expected in (("same_clock", 0), ("cumulative", 7)):
        policy = Committee([group], mode)
        seen = []
        for slot in range(7):
            obs = np.full((5, 11), 15 if slot > 2 else 1.)
            seen.append(policy(obs, 12*slot)[0])
        assert seen[:2] == [0, 0] and sum(bool(v) for v in seen) == int(expected != 0)
        assert policy.codes[0] == expected
        np.testing.assert_array_equal(replay([group], mode, measured), np.full(5, expected))
    assert decide([1, 2, 0, 0], "cumulative") == 0
    assert decide([1, 2, 0], "cumulative") == 1
    assert decide([1, 4, 4, 4, 0], "same_clock") == 4
    print("verified cumulative arrival, delayed votes, profile ties and strict majority")


if __name__ == "__main__":
    probe()
