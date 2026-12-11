"""
Experiment 85: its trials. Writes book/experiments/E85.json's trials.

Step 3 of the plan of 10 December 2026 (Track B 4-5, the tournament with memory): the hundred rules of the
grammar (gol_strategies.GRAMMAR) and the hundred rules that remember the last game (gol_strategies.MEMORY), two
hundred in all, dealt in equal numbers to every agent of a world under sense_last_game, so that the world
remembers the last game for the rules that read it. The panel, the era each world is dealt at, the deal seeds and
T are Experiment 84's (book/experiments/E84.json), so that the two can be read side by side: the rules of the
grammar play as they did there, now among rules that remember.

    python3 research/strategies/e85_pick.py     writes the trials into book/experiments/E85.json
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import e84_pick  # noqa: E402

EXPERIMENT = os.path.join(ROOT, "book", "experiments", "E85.json")
RULES = {"sense_last_game": True}


def main() -> None:
    with open(e84_pick.EXPERIMENT) as f:
        panel = json.load(f)["panel"]
    sets = [{"name": f"{w['condition']} ({w['run']}), dealt at {w['era']:,}",
             "items": [{"run": w["run"], "era": w["era"], "strategies": "both", "rules": RULES, "seed": s}
                       for s in e84_pick.DEAL_SEEDS]}
            for w in panel]
    with open(EXPERIMENT) as f:
        exp = json.load(f)
    exp["trials"] = {"kind": "ecology", "T": e84_pick.T, "workers": e84_pick.WORKERS, "sets": sets}
    exp["panel"] = panel
    with open(EXPERIMENT, "w") as f:
        json.dump(exp, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(sets)} worlds, {len(e84_pick.DEAL_SEEDS)} deals each, {e84_pick.T} iterations")


if __name__ == "__main__":
    main()
