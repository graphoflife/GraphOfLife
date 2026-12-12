"""
Experiment 88: its trials. Writes book/experiments/E88.json's trials.

Track B 5 of the plan of 10 December 2026, the tournament of pairs: the rules that did best when a hundred or two
hundred shared a world (Experiments 84 and 85) now meet two at a time. A world is filled with one rule (the
resident), left to settle, and a patch of a twentieth of its agents is given another (the invader). Every ordered
pair of the eight, so 56, in two worlds.

    the eight     the rules with the largest mean share of agents at the end of the 48 deals of Experiments 84
                  and 85 (research/strategies/e84.json, e85.json; a deal that died counts as nought)
    the worlds    two of Experiment 84's twelve, drawn by lot (seed 88), at the same kept world (iteration 3,000)
    settle        100 iterations of the resident alone, so that the world takes the resident's shape
    T             300 iterations after the patch is planted
    the patch     a twentieth of the agents, the nearest ones round an agent drawn with place 1

    python3 research/strategies/e88_pick.py     writes the trials into book/experiments/E88.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from typing import List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

EXPERIMENT = os.path.join(ROOT, "book", "experiments", "E88.json")
E84 = os.path.join(ROOT, "book", "experiments", "E84.json")
EIGHT = 8
LOT = 88
SETTLE = 100
T = 300
SIZE = 0.05
PLACE = "1"
WORKERS = 1


def leaders() -> List[str]:
    """The rules by their mean share of agents at the end of every deal of Experiments 84 and 85."""
    total: Counter = Counter()
    deals = 0
    for name in ("e84.json", "e85.json"):
        with open(os.path.join(HERE, name)) as f:
            for deal in json.load(f)["deals"]:
                deals += 1
                total.update(deal["shares"])
    ranked = sorted(total, key=lambda rule: (-total[rule] / deals, rule))
    return ranked[:EIGHT]


def main() -> None:
    with open(E84) as f:
        panel = json.load(f)["panel"]
    drawn = sorted(np.random.RandomState(LOT).choice(len(panel), 2, replace=False))
    worlds = [panel[i] for i in drawn]
    rules = leaders()
    sets = [{"name": f"resident {k + 1}: {resident}",
             "grid": {"run": [w["run"] for w in worlds], "era": worlds[0]["era"], "background": resident,
                      "settle": SETTLE, "strategy": [r for r in rules if r != resident], "size": SIZE,
                      "place": PLACE}}
            for k, resident in enumerate(rules)]
    assert len({w["era"] for w in worlds}) == 1
    with open(EXPERIMENT) as f:
        exp = json.load(f)
    exp["trials"] = {"kind": "invasion", "T": T, "workers": WORKERS, "sets": sets}
    exp["panel"] = worlds
    exp["rules"] = rules
    with open(EXPERIMENT, "w") as f:
        json.dump(exp, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(rules)} rules, {len(rules) * (len(rules) - 1)} ordered pairs, {len(worlds)} worlds:",
          ", ".join(w["condition"] for w in worlds))
    for k, r in enumerate(rules, 1):
        print(f"  {k}. {r}")


if __name__ == "__main__":
    main()
