"""
The phase picture of every recorded world (Goal 4 of the plan of 12 December 2026, G4.1).

A closed world keeps its tokens. In physics such a system (a fixed-energy sandpile) has an
active side, where things keep moving, and an absorbing side, where nothing can move any
more; the critical point between them sits at one density. Here the density is tokens per
agent, and the number of agents is not set by hand. This reader places every recorded world
on that picture, from its statistics alone (book/pages/physical-inspiration.md, "A critical
state as a goal").

For every run with statistics, over its settled life (iteration 100 on) and over its last
tenth of games:

    density     tokens per agent (meanTokens of the game rows)
    turnover    births and deaths in an iteration, a share of the agents
    moved       agents whose tokens changed in a game, a share of the agents
    absorbed    the run's last ten iterations had no birth, no death and no change of tokens:
                nothing can happen any more (an exact zero, no threshold)
    fate        died, too slow, playing, lived

Nothing here is a verdict. The standing claims (research/standing/standing.py) read it.

    python3 research/critical/phase.py       writes research/critical/phase.json, prints a summary
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "atlas"))

import gol_record  # noqa: E402
import gol_store  # noqa: E402
from gol_config import SimConfig  # noqa: E402
from scorecard import fate, runs  # noqa: E402

SETTLE = 100
OUT = os.path.join(HERE, "phase.json")
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "critical", "phase")
VERSION = 1
LAST = 10  # the last iterations that must all be still for a world to count as absorbed


def iterations(run_id: str) -> List[Dict[str, float]]:
    """One row an iteration: births and deaths of both phases, changes of the game, agents, density."""
    by: Dict[int, Dict[str, float]] = {}
    for r in gol_record.read_stats(run_id):
        it = int(r["iteration"])
        row = by.setdefault(it, {"births": 0, "deaths": 0, "moved": 0, "agents": None, "density": None})
        row["births"] += r.get("births") or 0
        row["deaths"] += (r.get("orphaned") or 0) + (r.get("starved") or 0)
        if r.get("phase") == 2:
            row["moved"] = (r.get("gainers") or 0) + (r.get("losers") or 0)
            row["agents"] = r.get("nodes_before") or r.get("nodes")
            row["density"] = r.get("meanTokens")
    return [dict(row, iteration=it) for it, row in sorted(by.items()) if row["agents"]]


def summary(rows: List[Dict[str, float]]) -> Optional[Dict[str, float]]:
    if not rows:
        return None
    turnover = [(r["births"] + r["deaths"]) / r["agents"] for r in rows]
    moved = [r["moved"] / r["agents"] for r in rows]
    return {"density": statistics.median(r["density"] for r in rows if r["density"] is not None),
            "turnover": statistics.median(turnover), "moved": statistics.median(moved),
            "agents": statistics.median(r["agents"] for r in rows)}


def card(run_id: str) -> Optional[Dict[str, Any]]:
    meta = gol_store.load_meta(run_id)
    cfg = SimConfig.from_dict(meta.get("config") or {})
    rows = iterations(run_id)
    settled = [r for r in rows if r["iteration"] >= SETTLE]
    if not settled:
        return None
    last = settled[-max(1, len(settled) // 10):]
    tail = rows[-LAST:]
    absorbed = len(tail) == LAST and all(r["births"] == 0 and r["deaths"] == 0 and r["moved"] == 0 for r in tail)
    return {"run": run_id, "fate": fate(meta), "played": int(meta.get("iteration") or 0),
            "closed": cfg.source == "off" and cfg.sink == "off", "game": bool(cfg.game),
            "contest": cfg.contest if cfg.game else "no game", "tokens": cfg.total_tokens,
            "settled": summary(settled), "end": summary(last), "absorbed": absorbed}


def cached(run_id: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(CACHE, f"{run_id}.json")
    stamp = os.path.getmtime(os.path.join(gol_store.BASE_DIR, run_id, "meta.json"))
    if os.path.exists(path):
        with open(path) as f:
            got = json.load(f)
        if got.get("version") == VERSION and got.get("stamp") == stamp:
            return got["card"]
    c = card(run_id)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "stamp": stamp, "card": c}, f)
    return c


def main() -> None:
    cards = [c for c in (cached(r) for r in runs()) if c]
    with open(OUT, "w") as f:
        json.dump({"settle": SETTLE, "last": LAST, "worlds": cards}, f, indent=1)
    print(f"{len(cards)} worlds with a settled life")
    for name, pick in (("died", lambda c: c["fate"] == "died"), ("absorbed", lambda c: c["absorbed"]),
                       ("lived, not absorbed", lambda c: c["fate"] != "died" and not c["absorbed"])):
        g = [c for c in cards if pick(c)]
        if not g:
            continue
        med = lambda key, part="end": statistics.median(c[part][key] for c in g)  # noqa: E731
        print(f"  {name:<22} {len(g):>4} worlds; at the end: tokens per agent {med('density'):.2f},"
              f" turnover {med('turnover'):.3f}, moved {med('moved'):.3f}")


if __name__ == "__main__":
    main()
