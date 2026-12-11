"""Experiment 83: do brains gain early, then stop, in worlds of every kind? Reads the contests; plays nothing.

Thirty worlds no trial had used, drawn by lot from many experiments (research/atlas/e83_pick.py), each played in
two pairs of eras: middle against early and last against middle, two coins a pair, one in each era's world. A
coin is two contests with one deal, the sides in swapped places (research/efficient/E50/e51.py reads them); its
score is the later brains' share of the agents. Pooled over the worlds, each coin one value, a pair's score is the
mean of its coins and its band two standard errors either side. The thesis (book/experiments/E83.json) holds if
middle against early has a band wholly above 0.5 and last against middle a band that includes 0.5 or lies below.

Beside it: each world alone, the worlds by kind, the share of the tokens, and whether a world's gains follow its
readings on the scorecard of what the recorded worlds show (research/atlas/outliers.json): the share of its mean
brain held and its lines against chance.

    python3 research/atlas/e83.py      prints the table and writes research/atlas/e83.json
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "efficient", "E50"))

import gol_plan  # noqa: E402
import e51  # noqa: E402

PAIRS = (("middle", "early"), ("last", "middle"))


def kind(experiment: str) -> str:
    """The groups of experiments of the page 'What the recorded worlds show'."""
    n = int(experiment[1:])
    return ("first experiments (1 to 39)" if n < 40 else "round 3 (40 to 42)" if n < 43
            else "long runs (43 to 48)" if n < 49 else "worlds of equals and head counts (49 to 78)" if n < 79
            else "since (79 on)")


def read(what: str = "share") -> Dict[str, Any]:
    draw = json.load(open(os.path.join(ROOT, "book", "experiments", "E83.json")))["draw"]
    played = e51.coins("E83", what=what)
    worlds: List[Dict[str, Any]] = []
    pooled: Dict[str, List[float]] = {f"{a} against {b}": [] for a, b in PAIRS}
    by_kind: Dict[str, Dict[str, List[float]]] = {}
    for w in draw:
        row = {"run": w["run"], "experiment": w["experiment"], "kind": kind(w["experiment"]),
               "played": w["played"]}
        for later, earlier in PAIRS:
            name = f"{later} against {earlier}"
            late, early = w[later], w[earlier]
            label = f"{w['run']}: {name} ({late:,} against {early:,})"
            values = [c["shares"][(w["run"], late)] for c in played if c["set"] == label]
            row[name] = e51.score(values)
            pooled[name] += values
            by_kind.setdefault(row["kind"], {}).setdefault(name, []).extend(values)
        worlds.append(row)
    out = {"what": what, "pooled": {k: e51.score(v) for k, v in pooled.items()},
           "by_kind": {k: {p: e51.score(v) for p, v in d.items()} for k, d in sorted(by_kind.items())},
           "worlds": worlds}
    first, second = (out["pooled"][f"{a} against {b}"] for a, b in PAIRS)
    out["thesis"] = {"verdict": ("confirmed" if first and second and first["low"] > 0.5 and second["low"] <= 0.5
                                 else "refuted")}
    return out


def beside_the_scorecard(worlds: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Rank correlations of each world's early gain and late gain with its scorecard readings."""
    path = os.path.join(HERE, "outliers.json")
    if not os.path.exists(path):
        return {}
    table = {r["run"]: r for r in json.load(open(path))["table"]}
    out = {}
    for reading in ("half_life", "held_first_last", "share_of_chance", "median_age", "agents"):
        for later, earlier in PAIRS:
            name = f"{later} against {earlier}"
            pairs = [(w[name]["score"], table[w["run"]].get(reading)) for w in worlds
                     if w.get(name) and w["run"] in table and isinstance(table[w["run"]].get(reading), (int, float))]
            if len(pairs) >= 8:
                x, y = np.array(pairs).T
                rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
                out[f"{name} ~ {reading}"] = {"worlds": len(pairs), "rank_correlation": float(np.corrcoef(rx, ry)[0, 1])}
    return out


def by_world(worlds: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Each world one value (the mean of its two coins), so that two coins of one world do not count as two
    worlds: all worlds, those that no era took whole (a score below 0.99), and B1 and B2 worlds apart.
    """
    def band(values: List[float]) -> Dict[str, Any]:
        v = np.array(values, dtype=float)
        se = float(v.std(ddof=1) / np.sqrt(v.size))
        return {"worlds": int(v.size), "score": float(v.mean()), "low": float(v.mean() - 2 * se),
                "high": float(v.mean() + 2 * se), "above": int((v > 0.5).sum()), "below": int((v < 0.5).sum())}
    out = {}
    for later, earlier in PAIRS:
        name = f"{later} against {earlier}"
        rows = [w for w in worlds if w.get(name)]
        out[name] = {"all": band([w[name]["score"] for w in rows]),
                     "none taken whole": band([w[name]["score"] for w in rows if w[name]["score"] < 0.99]),
                     "B1": band([w[name]["score"] for w in rows if w["run"].startswith("B1")]),
                     "B2": band([w[name]["score"] for w in rows if w["run"].startswith("B2")])}
    return out


def show(title: str, r: Any) -> str:
    return (f"{title:<58} " + ("no whole coin" if not r else
            f"{r['score']:.3f} ({r['low']:.3f} to {r['high']:.3f}); {r['coins']} coins, "
            f"{r['won']} above a half, {r['lost']} below"))


if __name__ == "__main__":
    out = read("share")
    out["tokens"] = read("tokens")["pooled"]
    out["beside"] = beside_the_scorecard(out["worlds"])
    out["by_world"] = by_world(out["worlds"])
    print("POOLED (the later brains' share of the agents)")
    for k, r in out["pooled"].items():
        print(show("  " + k, r))
    print("  share of the tokens:", {k: round(r["score"], 3) for k, r in out["tokens"].items() if r})
    print("BY KIND")
    for k, d in out["by_kind"].items():
        for p, r in d.items():
            print(show(f"  {k}: {p}", r))
    print("EACH WORLD")
    for w in out["worlds"]:
        cells = "  ".join(f"{p[:6]} {w[p]['score']:.2f}" if w.get(p) else f"{p[:6]}  -  "
                          for p in ("middle against early", "last against middle"))
        print(f"  {w['run']:<34} {w['experiment']:>4} {w['played']:>6,}  {cells}")
    print("EACH WORLD ONE VALUE", json.dumps(out["by_world"], indent=1))
    print("BESIDE THE SCORECARD", json.dumps(out["beside"], indent=1))
    print(out["thesis"])
    with open(os.path.join(HERE, "e83.json"), "w") as f:
        json.dump(out, f, indent=1)
