"""
Test 7 of did-evolution-happen.md, for the runs it applies to: how much room is left.

Step 4 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A 5). At an equilibrium no agent gains
by staking otherwise while the others keep their play. How much one agent would gain by its best reply to the
others, its exploitability (research/oee/checks/exploitability.py), says how far a population is from one. Read
at three kept worlds of a run (the first after the founders, the middle one and the last):

    exploitability  nodes an agent would hold more after the game with the best reply found, on average over
                    SAMPLE agents with three tokens or more and DRAWS draws of the others' random inputs (a lower
                    bound: the search tries a handful of replies)
    first, last     at the first and the last of the three
    shrinks         last over first: below 1, the population climbs towards a top; near 1 while the brains stop
                    improving, a plateau

The check knows the game whose stakes are placed all at once and decided by the largest stake, without pools,
islands, a guard against wealth or the prototype's rules, with the game on and the network free to change; other
runs are left out. Each kept world is played on for one iteration in memory, so that its messages are fresh, as
the check always did; nothing is recorded.

Over every run it applies to this takes many hours; `--per-condition` reads the first seed of each condition of
each experiment only (research/atlas/outliers.py names them).

    python3 research/atlas/room.py [--jobs 1] [--again] [--per-condition] [--only RUN ...]
        one file per run in GraphOfLifeRuns/.pilots/atlas/room/, the table in research/atlas/room.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "oee", "checks"))

import numpy as np  # noqa: E402

import gol_store  # noqa: E402
import exploitability  # noqa: E402

SAMPLE = 60
DRAWS = 4
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "room")
VERSION = 1


def applies(config: Dict[str, Any]) -> bool:
    return (config.get("contest", "largest") == "largest" and config.get("allocation", "full") == "full"
            and config.get("pool", "off") == "off" and not config.get("islands")
            and config.get("wealth_guard", "off") == "off" and not config.get("proto")
            and config.get("game", True) and config.get("network", "free") == "free")


def card(run_id: str) -> Dict[str, Any]:
    later = [a for a in gol_store.archived(run_id) if a > 0]
    eras = sorted({later[0], later[len(later) // 2], later[-1]})
    rows = []
    for at in eras:
        got = exploitability.analyse((run_id, at, DRAWS, SAMPLE, 1234))
        rows.append({"at": at, "agents": got["agents"], "exploitability": got["exploitability"],
                     "holds": got["actual"], "best": got["best"], "share_gaining_half": got["share_gaining_half"]})
    first, last = rows[0]["exploitability"], rows[-1]["exploitability"]
    return {"run": run_id, "eras": rows, "first": first, "last": last,
            "exploitability": float(np.mean([r["exploitability"] for r in rows])),
            "shrinks": last / first if first > 0 else None}


def cached(run_id: str, again: bool = False) -> Dict[str, Any]:
    path = os.path.join(CACHE, f"{run_id}.json")
    meta_path = os.path.join(gol_store.BASE_DIR, run_id, "meta.json")
    if not again and os.path.exists(path):
        with open(path) as f:
            kept = json.load(f)
        if kept.get("version") == VERSION and kept.get("mtime") == os.path.getmtime(meta_path):
            return kept["card"]
    try:
        got = card(run_id)
    except Exception as e:  # a kept world the check cannot read: say so, go on
        got = {"run": run_id, "error": f"{type(e).__name__}: {e}"}
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "mtime": os.path.getmtime(meta_path), "card": got}, f)
    return got


def runs() -> List[str]:
    """Finished runs the check applies to, with two kept worlds or more after the founders."""
    base = gol_store.BASE_DIR
    out = []
    for name in sorted(os.listdir(base)):
        if name.startswith((".", "trial-")) or not os.path.exists(os.path.join(base, name, "meta.json")):
            continue
        meta = gol_store.load_meta(name)
        if meta.get("status") == "running" or not applies(meta.get("config", {})):
            continue
        if len([a for a in gol_store.archived(name) if a > 0]) >= 2:
            out.append(name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--only", nargs="*", help="read these runs alone, and write no table")
    ap.add_argument("--count", action="store_true", help="say how many runs it applies to, and stop")
    ap.add_argument("--per-condition", action="store_true", help="one run of each experiment's condition")
    a = ap.parse_args()
    names = a.only or runs()
    if a.per_condition and not a.only:
        sys.path.insert(0, HERE)
        from outliers import experiments_of
        named, first = experiments_of(), {}
        for name in names:
            key = tuple((named.get(name) or {"experiment": name, "condition": None}).values())
            first.setdefault(key, name)
        names = sorted(first.values())
    print(f"{len(names)} runs the check applies to", flush=True)
    if a.count:
        return
    cards = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, c in enumerate(pool.map(cached, names, [a.again] * len(names))):
            cards.append(c)
            if a.only or (k + 1) % 10 == 0:
                print(f"  {k + 1} of {len(names)}" + (f": {json.dumps(c)[:500]}" if a.only else ""), flush=True)
    if not a.only:
        with open(os.path.join(HERE, "room.json"), "w") as f:
            json.dump({"sample": SAMPLE, "draws": DRAWS, "worlds": cards}, f, indent=0)
    got = [c for c in cards if c.get("shrinks") is not None]
    print(f"{len(got)} read, {sum('error' in c for c in cards)} with errors")


if __name__ == "__main__":
    main()
