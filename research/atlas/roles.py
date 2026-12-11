"""
Test 11 of did-evolution-happen.md, for every run with kept worlds: roles in the network.

Step 4 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A 5). Do agents in different places of
the network carry different brains? In each kept world, the agents with the most links (the top quarter by
degree) and the fewest (the bottom quarter) give AGENTS brains each; all are shown the same SITUATIONS situations
of that world, and two brains are as far apart as the share of situations in which they decide differently (the
child's share, the first token's place; research/atlas/expressed.py).

    roles       the mean distance between a hub's brain and a leaf's, over the mean distance between two brains
                of the same group. Above 1: hubs and leaves carry brains of different kinds
    by_chance   the same with the agents' places shuffled (SHUFFLES times): what the ratio is when place has
                nothing to do with brain, the floor
    roles_over_chance
                the ratio of the two, averaged over the kept worlds read. Above 1: roles

A world whose quarters cannot be told apart by degree (a ring where all have as many links) is left out. Up to
KEPT kept worlds after the founders are read, spread evenly. Plays nothing.

    python3 research/atlas/roles.py [--jobs 1] [--again] [--only RUN ...]
        one file per run in GraphOfLifeRuns/.pilots/atlas/roles/, the table in research/atlas/roles.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict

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
from kinds import distances  # noqa: E402

AGENTS = 20         # from each of the two groups
SITUATIONS = 30
SHUFFLES = 200
KEPT = 5
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "roles")
VERSION = 1


def ratio(D: np.ndarray, hub: np.ndarray) -> float:
    """Mean distance across the two groups over mean distance within them."""
    across = D[np.ix_(hub, ~hub)].mean()
    same = np.concatenate([D[np.ix_(g, g)][~np.eye(g.sum(), dtype=bool)] for g in (hub, ~hub)]).mean()
    return float(across / same) if same > 0 else float("nan")


def world_reading(run_id: str, at: int, cfg: Any, seed: int) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    world, _, _ = probe.world_at(run_id, at)
    world.rng = np.random.RandomState(seed + 1)
    living = [u for u, b in world.brains.items() if b.brain_id < GraphOfLife.STRATEGY_BASE]
    if len(living) < 8:
        return {"at": at, "agents": len(living)}
    degree = np.array([world.G.degree(u) for u in living])
    low, high = np.quantile(degree, 0.25), np.quantile(degree, 0.75)
    if high <= low:
        return {"at": at, "agents": len(living), "skipped": "one degree"}
    hubs = [u for u, d in zip(living, degree) if d >= high and d > low]
    leaves = [u for u, d in zip(living, degree) if d <= low and d < high]
    take = lambda xs: [xs[i] for i in rng.choice(len(xs), size=min(AGENTS, len(xs)), replace=False)]  # noqa: E731
    hubs, leaves = take(hubs), take(leaves)
    if len(hubs) < 2 or len(leaves) < 2:
        return {"at": at, "agents": len(living), "skipped": "too few in a group"}
    asked = situations(world, SITUATIONS, rng)
    heads = GraphOfLife.build_heads(cfg)
    prints = np.array([decisions(world.brains[u], asked, heads, cfg) for u in hubs + leaves])
    D = distances(prints, prints)
    hub = np.arange(len(prints)) < len(hubs)
    real = ratio(D, hub)
    shuffled = [ratio(D, rng.permutation(hub)) for _ in range(SHUFFLES)]
    return {"at": at, "agents": len(living), "hubs": len(hubs), "leaves": len(leaves),
            "hub_degree": float(degree[degree >= high].mean()), "leaf_degree": float(degree[degree <= low].mean()),
            "roles": real, "by_chance": float(np.nanmean(shuffled)),
            "above_chance": float(np.mean(np.array(shuffled) < real))}


def card(run_id: str) -> Dict[str, Any]:
    cfg = probe.config(run_id)
    if cfg.proto:
        return {"run": run_id, "skipped": "the prototype's brain"}
    later = [a for a in gol_store.archived(run_id) if a > 0]
    if not later:
        return {"run": run_id, "skipped": "no kept world after the founders"}
    if len(later) > KEPT:
        later = [later[i] for i in np.linspace(0, len(later) - 1, KEPT).round().astype(int)]
    worlds = [world_reading(run_id, at, cfg, 4000 + k) for k, at in enumerate(later)]
    read = [w for w in worlds if w.get("roles") is not None and w["roles"] == w["roles"] and w["by_chance"] > 0]
    out: Dict[str, Any] = {"run": run_id, "worlds": worlds}
    if read:
        out["roles_over_chance"] = float(np.mean([w["roles"] / w["by_chance"] for w in read]))
        out["roles"] = float(np.mean([w["roles"] for w in read]))
        out["above_chance"] = float(np.mean([w["above_chance"] for w in read]))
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
        with open(os.path.join(HERE, "roles.json"), "w") as f:
            json.dump({"agents": AGENTS, "situations": SITUATIONS, "shuffles": SHUFFLES, "worlds": cards}, f,
                      indent=0)
    got = [c for c in cards if c.get("roles_over_chance") is not None]
    print(f"{len(got)} read, {sum('skipped' in c for c in cards)} skipped, {sum('error' in c for c in cards)} with "
          f"errors")


if __name__ == "__main__":
    main()
