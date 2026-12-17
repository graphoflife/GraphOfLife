"""
The shared statistics of the readers (research/method/stats.py) and the
standing claims (research/standing/), held to answers known in advance.

    python3 tests/test_method.py
"""

from __future__ import annotations

import importlib.util
import os
import sys

import runner  # first: the repository on the path, and a runs folder of the tests' own

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.join(ROOT, path)))
    spec.loader.exec_module(module)
    return module


S = _module("research/method/stats.py", "method_stats")


def test_a_spread_of_a_tenth_and_an_effect_of_a_tenth_need_eight_worlds():
    # (1.96 + 0.84)^2 = 7.85: the textbook number for power 0.8 at two-sided 0.05.
    assert S.worlds_needed(0.1, 0.1) == 8
    assert S.worlds_needed(0.1, 0.1, arms=2) == 16
    assert S.worlds_needed(0.1, 0.05) == 32


def test_the_smallest_effect_is_the_inverse_of_the_worlds_needed():
    for sd, n in ((0.1, 8), (0.25, 50), (0.03, 4)):
        e = S.smallest_effect(sd, n)
        assert S.worlds_needed(sd, e) <= n + 1
        assert S.worlds_needed(sd, e * 1.01) <= n


def test_the_band_is_two_standard_errors_and_counts_both_sides():
    b = S.band([0.4, 0.5, 0.6, 0.7], centre=0.5)
    assert b["n"] == 4 and abs(b["mean"] - 0.55) < 1e-12
    se = np.std([0.4, 0.5, 0.6, 0.7], ddof=1) / 2
    assert abs(b["high"] - (0.55 + 2 * se)) < 1e-12
    assert b["above"] == 2 and b["below"] == 1
    assert S.band([0.5]) is None


def test_the_sign_test_counts_a_fair_coins_tail():
    # 18 of 18 one way: 2^-18; 15 of 20: (C(20,15) + ... + C(20,20)) / 2^20 = 21700 / 1048576.
    assert abs(S.at_least_by_chance(18, 18) - 2 ** -18) < 1e-15
    assert abs(S.at_least_by_chance(15, 20) - 21700 / 2 ** 20) < 1e-15
    assert S.at_least_by_chance(0, 7) == 1.0
    for k, n in ((-1, 3), (4, 3)):
        try:
            S.at_least_by_chance(k, n)
            raise AssertionError(f"{k} of {n} was taken as a count of tosses")
        except ValueError:
            pass


def test_spearman_averages_ties_and_knows_a_flat_side():
    assert abs(S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert S.spearman([1, 2, 3], [5, 5, 5]) is None
    assert list(S.ranks([3, 1, 3, 2])) == [3.5, 1, 3.5, 2]


def test_pooled_spread_ignores_differences_between_conditions():
    # Two conditions far apart, each with the same small spread: the pooled spread is that small spread.
    p = S.pooled_sd([[0.1, 0.2, 0.3], [0.8, 0.9, 1.0]])
    assert abs(p["sd"] - 0.1) < 1e-12 and p["worlds"] == 6 and p["free"] == 4
    assert S.pooled_sd([[0.5]]) is None


def _standing():
    return _module("research/standing/standing.py", "standing_claims")


def test_a_standing_claim_reads_only_the_worlds_it_is_about_and_says_not_shown_when_it_cannot_tell():
    st = _standing()
    claim = {"id": "t", "where": lambda w: w["contest"] == "lottery", "value": lambda w: w["lines"],
             "kind": "not above", "centre": 1.0, "matters": 0.1, "split": "family"}
    rng = np.random.default_rng(1)
    worlds = ([{"family": "B1", "contest": "lottery", "lines": 1 + rng.normal(0, 0.03), "experiments": ["E1"]}
               for _ in range(30)]
              + [{"family": "B2", "contest": "lottery", "lines": v, "experiments": ["E2"]} for v in (0.6, 1.5)]
              + [{"family": "B1", "contest": "largest", "lines": 9.0, "experiments": ["E3"]}] * 5
              + [{"family": "B1", "contest": "lottery", "lines": None, "experiments": ["E4"]}] * 5)
    parts = {p["part"]: p for p in st.read(claim, worlds)}
    assert parts["B1"]["worlds"] == 30 and parts["B1"]["experiments"] == ["E1"]
    assert parts["B1"]["outcome"] == "holds"
    assert parts["B2"]["outcome"] == "not shown"
    high = [{"family": "B1", "contest": "lottery", "lines": 1.3 + rng.normal(0, 0.03), "experiments": []}
            for _ in range(10)]
    assert st.read(claim, high)[0]["outcome"] == "fails"


def test_a_claim_of_two_groups_compares_their_means():
    st = _standing()
    claim = {"kind": "higher in", "centre": 0.0, "matters": 0.1}
    assert st.judge(claim, [1.0] * 8 + [0.0] * 2, [0.0] * 18 + [1.0] * 2)["outcome"] == "holds"
    # Equal groups: twenty worlds a group cannot rule out a difference of a tenth, two hundred can.
    assert st.judge(claim, [1.0] * 2 + [0.0] * 18, [1.0] * 2 + [0.0] * 18)["outcome"] == "not shown"
    assert st.judge(claim, [1.0] * 20 + [0.0] * 180, [1.0] * 20 + [0.0] * 180)["outcome"] == "fails"


def test_a_claim_found_by_looking_is_judged_only_on_worlds_made_after_it():
    st = _standing()
    rng = np.random.default_rng(2)
    claim = {"where": lambda w: True, "value": lambda w: w["y"], "against": lambda w: w["x"],
             "kind": "falls with", "centre": 0.0, "matters": 0.1, "since": "2026-12-12T12:00:00"}
    old = [{"x": x, "y": -x + rng.normal(0, 0.1), "created": 0.0, "experiments": []} for x in rng.random(40)]
    parts = st.read(claim, old)
    assert parts[0]["part"] == "new worlds" and parts[0]["outcome"] == "not shown"
    assert "as found" in parts[1]["part"] and parts[1]["rho"] < -0.8
    new = [{"x": x, "y": -x + rng.normal(0, 0.1), "created": 2e9, "experiments": []} for x in rng.random(40)]
    assert st.read(claim, old + new)[0]["outcome"] == "holds"
    flat = [{"x": x, "y": rng.random(), "created": 2e9, "experiments": []} for x in rng.random(2000)]
    assert st.read(claim, flat)[0]["outcome"] == "fails"


if __name__ == "__main__":
    sys.exit(runner.main(globals()))
