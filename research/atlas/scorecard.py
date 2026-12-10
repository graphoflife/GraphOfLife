"""
One scorecard for every recorded world: the readings that need only a run's statistics.

Step 2 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A): every world the lab has
recorded, whatever its settings, read the same way, so that worlds of different experiments can be set side by
side and an observation made in one can be looked for in all. This first card needs only `stats.jsonl`, which
every lab run has whole; readings from frames and kept worlds come in later cards.

Every reading is taken from iteration SETTLE on (the screen's settled life) to the last iteration a world
played. A world that played fewer than MIN_ITERATIONS after SETTLE gets its fate and nothing else.

    fate            how the run ended: died, too slow, still playing, or lived (did not die)
    played          iterations played
    agents          median agents after the game, and how much they swing (`agents_cv`: spread over mean)
    links           median links an agent
    gini            median Gini coefficient of the agents' tokens
    genotypes       median distinct brains a living agent (1 = every agent its own brain)
    births          births an agent an iteration (reproduction phase: births over the agents before it)
    culled          agents culled an iteration, as a share, both cleanups added
    starved         agents starved an iteration, as a share, both cleanups added
    dimension       median dimension (heavy rows)
    drift_*         for agents, links, gini, genotypes and dimension: the rank correlation of the reading
                    with time over the second half of what was played. Near 0 is a world that stands still;
                    near +1 or -1 one that keeps moving one way.
    change_*        the same readings: second half's median over the first half's, less one

    python3 research/atlas/scorecard.py [--jobs 2] [--again]
        reads every run under GraphOfLifeRuns that has a stats.jsonl (contests have none), keeps one file per
        run in GraphOfLifeRuns/.pilots/atlas/scorecard/, and writes research/atlas/scorecard.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import gol_record  # noqa: E402
import gol_store  # noqa: E402

SETTLE = 100
MIN_ITERATIONS = 100
DRIFTING = ("agents", "links", "gini", "genotypes", "dimension")
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "scorecard")
VERSION = 1


def rank_correlation(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Spearman's rank correlation, ties broken by order: enough for a series without long flat stretches."""
    if len(x) < 10 or np.all(y == y[0]):
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def fate(meta: Dict[str, Any]) -> str:
    """Died, stopped as too slow, still playing, or lived: did not die in what it played (a run stops when it
    has played what its plan asked, or when a plan was stopped early)."""
    status = meta.get("status")
    return {"extinct": "died", "too_slow": "too slow", "running": "playing"}.get(status, "lived")


def card(run_id: str) -> Dict[str, Any]:
    meta = gol_store.load_meta(run_id)
    cfg = meta.get("config") or {}
    out: Dict[str, Any] = {"run": run_id, "fate": fate(meta), "played": int(meta.get("iteration") or 0),
                           "tokens": cfg.get("total_tokens"), "set": (meta.get("lab") or {}).get("set")}
    games, repro = [], {}
    starved: Dict[int, float] = {}
    culled: Dict[int, float] = {}
    for r in gol_record.read_stats(run_id):
        t = int(r["iteration"])
        if t < SETTLE:
            continue
        before = (r.get("nodes") or 0) + (r.get("starved") or 0) + (r.get("orphaned") or 0)
        if before:
            culled[t] = culled.get(t, 0.0) + (r.get("orphaned") or 0) / before
            starved[t] = starved.get(t, 0.0) + (r.get("starved") or 0) / before
        if r["phase"] == 1:
            if r.get("births") is not None and r.get("nodes_before"):
                repro[t] = r["births"] / r["nodes_before"]
        elif r.get("nodes"):
            games.append((t, r["nodes"], r.get("meanDegree"), r.get("gini"),
                          (r.get("distinctBrains") or 0) / r["nodes"], r.get("dimension") if r.get("_heavy") else None))
    if len(games) < MIN_ITERATIONS:
        return out
    a = np.array([[np.nan if v is None else float(v) for v in g] for g in games])
    t = a[:, 0]
    series = {"agents": a[:, 1], "links": a[:, 2], "gini": a[:, 3], "genotypes": a[:, 4], "dimension": a[:, 5]}
    for name, v in series.items():
        ok = np.isfinite(v)
        out[name] = float(np.median(v[ok])) if ok.any() else None
    out["agents_cv"] = float(np.std(series["agents"]) / np.mean(series["agents"]))
    out["births"] = float(np.mean(list(repro.values()))) if repro else None
    out["culled"] = float(np.mean(list(culled.values()))) if culled else None
    out["starved"] = float(np.mean(list(starved.values()))) if starved else None
    middle = (t[0] + t[-1]) / 2
    for name in DRIFTING:
        v = series[name]
        ok = np.isfinite(v)
        first, second = ok & (t < middle), ok & (t >= middle)
        out[f"drift_{name}"] = rank_correlation(t[second], v[second]) if second.sum() >= 10 else None
        if first.any() and second.any() and np.median(v[first]) != 0:
            out[f"change_{name}"] = float(np.median(v[second]) / np.median(v[first]) - 1)
        else:
            out[f"change_{name}"] = None
    return out


def cached(run_id: str, again: bool = False) -> Dict[str, Any]:
    path = os.path.join(CACHE, f"{run_id}.json")
    meta_path = os.path.join(gol_store.BASE_DIR, run_id, "meta.json")
    if not again and os.path.exists(path):
        with open(path) as f:
            kept = json.load(f)
        # A run still playing is read again; a finished one is kept.
        if kept.get("version") == VERSION and kept.get("mtime") == os.path.getmtime(meta_path):
            return kept["card"]
    got = card(run_id)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "mtime": os.path.getmtime(meta_path), "card": got}, f)
    return got


def runs() -> List[str]:
    base = gol_store.BASE_DIR
    return sorted(name for name in os.listdir(base)
                  if not name.startswith((".", "trial-"))
                  and os.path.exists(os.path.join(base, name, "stats.jsonl"))
                  and os.path.exists(os.path.join(base, name, "meta.json")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--again", action="store_true")
    a = ap.parse_args()
    names = runs()
    with ProcessPoolExecutor(a.jobs) as pool:
        cards = list(pool.map(cached, names, [a.again] * len(names), chunksize=4))
    with open(os.path.join(HERE, "scorecard.json"), "w") as f:
        json.dump({"settle": SETTLE, "worlds": cards}, f, indent=0)
    read = [c for c in cards if "agents" in c]
    print(f"{len(cards)} runs, {len(read)} read ({sum(c['fate'] == 'lived' for c in read)} lived to the end)")


if __name__ == "__main__":
    main()
