"""
Test 10 of did-evolution-happen.md, for every run with kept worlds: kinds of strategy over time.

Step 4 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A 5). Every brain gets a fingerprint:
what it decides (the child's share it would give, and where its first token goes) in one fixed set of situations,
SITUATIONS drawn from each kept world read, so that every era is asked the same questions. Two brains are as far
apart as the share of situations in which they decide differently. No kinds are cut out with a threshold; what is
read is continuous:

    novelty     for each era after the first read, how far its brains are from the nearest brain of any earlier
                era, over how far they are from the nearest other brain of their own era. Above 1: the era's
                brains are further from the whole past than from each other, a kind the world had not had; near
                1 or below: what it plays was played before
                Not a verdict against 1: contemporaries share recent ancestors, so a world where nothing is
                selected also makes novelty above 1. (A null that gave the era before as many fresh changes as
                its lines went through, each brain on its own, came out near 1 for that reason: it has no shared
                ancestry. It was dropped, 11 December 2026.) Read across worlds: which make more of it.
    late_novelty
                the mean novelty of the second half of the eras: does the world keep making new kinds?
    spread      how far apart two brains of one era decide, on average (and spread_first, spread_last)
    from_founders
                how far the last era's brains are from the founders' (the random brains of iteration 0)

AGENTS brains of distinct genotypes (a clone decides as its twin does) are drawn from each of up to KEPT kept
worlds (after the founders), spread evenly. Plays nothing.

    python3 research/atlas/kinds.py [--jobs 1] [--again] [--only RUN ...]
        one file per run in GraphOfLifeRuns/.pilots/atlas/kinds/, the table in research/atlas/kinds.json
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
sys.path.insert(0, os.path.join(ROOT, "research", "efficient"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import gol_store  # noqa: E402
import GraphOfLife  # noqa: E402
import probe  # noqa: E402
from expressed import decisions, situations  # noqa: E402

AGENTS = 30
SITUATIONS = 8      # from each kept world read
KEPT = 8
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "kinds")
VERSION = 3


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)): the share of situations in which two fingerprints differ."""
    return (a[:, None, :, :] != b[None, :, :, :]).any(axis=3).mean(axis=2)


def card(run_id: str) -> Dict[str, Any]:
    cfg = probe.config(run_id)
    if cfg.proto:
        return {"run": run_id, "skipped": "the prototype's brain"}
    every = gol_store.archived(run_id)
    later = [a for a in every if a > 0]
    if len(later) < 2:
        return {"run": run_id, "skipped": "fewer than two kept worlds after the founders"}
    if len(later) > KEPT:
        later = [later[i] for i in np.linspace(0, len(later) - 1, KEPT).round().astype(int)]
    eras = ([0] if 0 in every else []) + later
    rng = np.random.RandomState(3000)
    heads = GraphOfLife.build_heads(cfg)
    asked, drawn = [], {}
    for at in eras:
        world, _, _ = probe.world_at(run_id, at)
        world.rng = np.random.RandomState(at + 1)
        asked += situations(world, SITUATIONS, rng)
        one = {}
        for u in sorted(world.brains):
            if world.brains[u].brain_id < GraphOfLife.STRATEGY_BASE:
                one.setdefault(world.brains[u].brain_id, world.brains[u])
        ids = sorted(one)
        drawn[at] = [one[int(g)] for g in rng.choice(ids, size=min(AGENTS, len(ids)), replace=False)] if ids else []
    prints = {at: np.array([decisions(b, asked, heads, cfg) for b in brains]) for at, brains in drawn.items()
              if len(brains) >= 2}
    read = [at for at in later if at in prints]
    if len(read) < 2:
        return {"run": run_id, "skipped": "fewer than two eras with living brains"}
    def novelty(now: np.ndarray, past: np.ndarray) -> Any:
        own = distances(now, now)
        np.fill_diagonal(own, np.nan)
        near_own = np.nanmin(own, axis=1).mean()
        return float(distances(now, past).min(axis=1).mean() / near_own) if near_own > 0 else None

    rows = []
    for k, at in enumerate(read):
        own = distances(prints[at], prints[at])
        np.fill_diagonal(own, np.nan)
        row: Dict[str, Any] = {"at": at, "spread": float(np.nanmean(own))}
        if k:
            past = np.concatenate([prints[e] for e in read[:k]])
            row["novelty"] = novelty(prints[at], past)
        rows.append(row)
    novel = [r["novelty"] for r in rows[1:] if r.get("novelty") is not None]
    out: Dict[str, Any] = {"run": run_id, "eras": rows, "spread_first": rows[0]["spread"],
                           "spread_last": rows[-1]["spread"], "spread": float(np.mean([r["spread"] for r in rows])),
                           "novelty": float(np.mean(novel)) if novel else None,
                           "late_novelty": float(np.mean(novel[len(novel) // 2:])) if novel else None}
    if 0 in prints:
        out["from_founders"] = float(distances(prints[read[-1]], prints[0]).mean())
    return out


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
    except Exception as e:  # a kept world the engine no longer reads: say so, go on
        got = {"run": run_id, "error": f"{type(e).__name__}: {e}"}
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "mtime": os.path.getmtime(meta_path), "card": got}, f)
    return got


def main() -> None:
    from expressed import runs
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--only", nargs="*", help="read these runs alone, and write no table")
    a = ap.parse_args()
    names = a.only or runs()
    print(f"{len(names)} runs with kept worlds", flush=True)
    cards = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, c in enumerate(pool.map(cached, names, [a.again] * len(names))):
            cards.append(c)
            if a.only or (k + 1) % 25 == 0:
                print(f"  {k + 1} of {len(names)}" + (f": {json.dumps(c)[:600]}" if a.only else ""), flush=True)
    if not a.only:
        with open(os.path.join(HERE, "kinds.json"), "w") as f:
            json.dump({"agents": AGENTS, "situations": SITUATIONS, "worlds": cards}, f, indent=0)
    got = [c for c in cards if c.get("novelty") is not None]
    print(f"{len(got)} read, {sum('skipped' in c for c in cards)} skipped, {sum('error' in c for c in cards)} with "
          f"errors")


if __name__ == "__main__":
    main()
