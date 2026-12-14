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
TOKENS: Dict[str, int] = {}


def result(run_id: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(gol_store.run_dir(run_id), "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["result"]


def shares(got: Dict[str, Any]) -> Tuple[float, float, bool, int, int]:
    """
    The invader's share of the agents when planted and at the end, whether the world died, and the resident's
    world when the invader was planted: its agents and its richest agent's tokens.
    """
    series = got["series"]
    first, last = series[0], series[-1]
    planted = first["mine"] / first["agents"] if first["agents"] else 0.0
    end = last["mine"] / last["agents"] if last["agents"] else 0.0
    return planted, end, last["agents"] == 0, int(first["agents"]), int(first["richest"])


def explained(rows: List[Tuple[Any, int]]) -> float:
    """The share of the variance of the outcomes (0 or 1) that the groups' means take up."""
    y = np.array([v for _, v in rows], float)
    total = ((y - y.mean()) ** 2).sum()
    groups: Dict[Any, List[int]] = {}
    for g, v in rows:
        groups.setdefault(g, []).append(v)
    return float(sum(len(v) * (np.mean(v) - y.mean()) ** 2 for v in groups.values()) / total) if total else 0.0


def what_decides(cells: Dict[Tuple[str, str], Dict[str, Tuple]], worlds: List[str],
                 draws: int = 2000, seed: int = 88) -> Dict[str, Any]:
    """
    Read 14 December 2026: does a planting's outcome (the invader's share grew or not) go with the resident's
    world (its rule in that world) or with the invader (its rule in that world)? Each as the share of the
    outcomes' variance its groups take up, against the same with the outcomes shuffled within each world.
    """
    trials = [(w, resident, invader, int(by[w][1] > by[w][0]))
              for (resident, invader), by in cells.items() for w in worlds if w in by]
    real = {"resident": explained([((w, r), g) for w, r, _, g in trials]),
            "invader": explained([((w, i), g) for w, _, i, g in trials])}
    rng = np.random.default_rng(seed)
    null = {k: [] for k in real}
    outcomes = np.array([g for *_, g in trials])
    for _ in range(draws):
        shuffled = outcomes.copy()
        for w in worlds:
            idx = [k for k, t in enumerate(trials) if t[0] == w]
            shuffled[idx] = rng.permutation(shuffled[idx])
        null["resident"].append(explained([((t[0], t[1]), int(g)) for t, g in zip(trials, shuffled)]))
        null["invader"].append(explained([((t[0], t[2]), int(g)) for t, g in zip(trials, shuffled)]))
    return {k: {"real": round(real[k], 3), "shuffled_median": round(float(np.median(null[k])), 3),
                "shuffled_99": round(float(np.quantile(null[k], 0.99)), 3),
                "p": round(float((1 + sum(n >= real[k] for n in null[k])) / (draws + 1)), 4)} for k in real}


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
    for w in worlds:
        TOKENS[w] = int(gol_store.load_meta(w)["config"]["total_tokens"])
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
    per_world = {}
    for w in worlds:
        inv = {(i, r): by[w][1] > by[w][0] for (r, i), by in whole.items()}
        circ = [c for c in itertools.permutations(rules, 3)
                if c[0] == min(c) and all(inv.get((c[k], c[(k + 1) % 3])) for k in range(3))]
        settled = {}
        for r in rules:
            got = [by[w] for (res, _), by in whole.items() if res == r]
            if got:
                settled[r] = {"agents": got[0][3], "richest_share": round(got[0][4] / TOKENS[w], 3),
                              "invaders_grew": sum(g[1] > g[0] for g in got), "invaders": len(got)}
        per_world[w] = {"circles": len(circ), "grew": sum(inv.values()),
                        "died_out": sum(by[w][1] == 0 for by in whole.values()),
                        "took_all": sum(by[w][1] == 1 for by in whole.values()),
                        "uninvaded": [r for r in rules if not any(inv.get((o, r)) for o in rules if o != r)],
                        "settled": settled}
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
        "per_world": per_world,
        "what_decides": what_decides(whole, worlds) if complete else None,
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
