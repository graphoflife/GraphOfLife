"""
Experiment 88's reader: the eight best rules two at a time (book/experiments/E88.json).

For every ordered pair (resident, invader) and world: the invader's share of the world's agents when it was
planted and at the end (nought if it or the world died out). The invader invades the resident if the mean of
its end shares over the worlds is larger than the mean of its planted shares. Then the thesis: no circle of
three, and one rule invaded by none.

Beside it: pairs that invade both ways and neither way, agreement of the worlds pair by pair, each rule's
invasions made and suffered against its place in Experiments 84 and 85 (rank correlation), and the worlds that
died. The rank correlations are of a rule's place (1 the best) with how many it invades (negative: the
better placed invade more) and with how many invade it (positive: the better placed are invaded less).

    python3 research/strategies/e88.py      prints the reading and writes research/strategies/e88.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import gol_plan  # noqa: E402
import gol_store  # noqa: E402

NAME = "E88"


def result(run_id: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(gol_store.run_dir(run_id), "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["result"]


def shares(got: Dict[str, Any]) -> Tuple[float, float, bool]:
    """The invader's share of the agents when planted and at the end, and whether the world died."""
    series = got["series"]
    first, last = series[0], series[-1]
    planted = first["mine"] / first["agents"] if first["agents"] else 0.0
    end = last["mine"] / last["agents"] if last["agents"] else 0.0
    return planted, end, last["agents"] == 0


def rank_correlation(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    with open(os.path.join(ROOT, "book", "experiments", f"{NAME}.json")) as f:
        plan = json.load(f)
    rules: List[str] = plan["rules"]
    worlds = [w["run"] for w in plan["panel"]]
    cells: Dict[Tuple[str, str], Dict[str, Tuple[float, float, bool]]] = {}
    played = waiting = 0
    for spec in gol_plan.experiment_runs(NAME):
        t = spec.trial
        got = result(spec.run_id)
        if got is None:
            waiting += 1
            continue
        played += 1
        cells.setdefault((t["background"], t["strategy"]), {})[t["run"]] = shares(got)

    whole = {pair: by for pair, by in cells.items() if len(by) == len(worlds)}
    invades: Dict[Tuple[str, str], bool] = {}
    table = []
    for (resident, invader), by in sorted(whole.items()):
        planted = float(np.mean([by[w][0] for w in worlds]))
        end = float(np.mean([by[w][1] for w in worlds]))
        invades[(invader, resident)] = end > planted
        table.append({"resident": resident, "invader": invader, "planted": round(planted, 4), "end": round(end, 4),
                      "invades": end > planted,
                      "worlds": {w: {"planted": round(by[w][0], 4), "end": round(by[w][1], 4), "died": by[w][2]}
                                 for w in worlds}})

    complete = len(invades) == len(rules) * (len(rules) - 1)
    circles = [c for c in itertools.permutations(rules, 3)
               if c[0] == min(c) and all(invades.get((c[i], c[(i + 1) % 3])) for i in range(3))]
    invaded_by = {r: sum(invades.get((o, r), False) for o in rules if o != r) for r in rules}
    invading = {r: sum(invades.get((r, o), False) for o in rules if o != r) for r in rules}
    both = sum(bool(invades.get((a, b)) and invades.get((b, a))) for a, b in itertools.combinations(rules, 2))
    neither = sum((a, b) in invades and (b, a) in invades and not invades[(a, b)] and not invades[(b, a)]
                  for a, b in itertools.combinations(rules, 2))
    agree = [(row["worlds"][worlds[0]]["end"] > row["worlds"][worlds[0]]["planted"])
             == (row["worlds"][worlds[1]]["end"] > row["worlds"][worlds[1]]["planted"]) for row in table]
    place = list(range(1, len(rules) + 1))
    reading = {
        "played": played, "waiting": waiting, "pairs": len(invades),
        "circles": [list(c) for c in circles],
        "uninvaded": [r for r in rules if invaded_by[r] == 0],
        "invaded_by": invaded_by, "invading": invading,
        "both_ways": both, "neither_way": neither,
        "worlds_agree": (sum(agree) / len(agree)) if agree else None,
        "place_vs_invading": rank_correlation(place, [invading[r] for r in rules]) if complete else None,
        "place_vs_invaded": rank_correlation(place, [invaded_by[r] for r in rules]) if complete else None,
        "worlds_died": sum(v["died"] for row in table for v in row["worlds"].values()),
    }
    if not complete:
        reading["thesis"] = f"not yet: {len(invades)} of {len(rules) * (len(rules) - 1)} pairs read"
    else:
        reading["thesis"] = "holds" if not circles and reading["uninvaded"] else "refuted"
    with open(os.path.join(HERE, "e88.json"), "w") as f:
        json.dump({"reading": reading, "table": table}, f, indent=1)
    print(json.dumps(reading, indent=1))


if __name__ == "__main__":
    main()
