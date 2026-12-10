"""
The second card for every recorded world: what its kept worlds say about its agents and their brains.

Step 2 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A): the readings of kept worlds that
Experiment 48 made for three worlds (research/long/e48.py, `kept` and `held`), made for every run that kept three
worlds or more. A kept world is the whole world at one iteration (archive/world_<it>.npz). Plays nothing.

The world kept at iteration 0 holds the founders' random brains and is left out. For each later kept world:

    agents, median_age, oldest     how many agents, and how old they are (iterations since birth)
    brains, commonest              distinct brains, and the share of the agents holding the commonest one
    alike                          the mean cosine between two agents' brains, over all pairs: 1 for one brain
                                   everywhere, near 0 for brains drawn afresh. A brain is the row of all its weights.
    agents_from_before             the share of the agents that were alive at the kept world before
    brains_from_before             the share of the agents whose brain (by its id) was there before

Between kept worlds, the mean brain (the average of every weight over the agents):

    held                           for every lag between two kept worlds, the mean cosine of their mean brains:
                                   the share of the brain still there. `noise` is the cosine of two unrelated rows
                                   of as many numbers; a held near it is nothing held.
    half_life                      the shortest lag, in iterations, at which held falls below one half; None if it
                                   never does within the run
    held_first_last                held between the first and the last kept world read
    exponent                       how the distance between two mean brains grows with the lag, in units of the
                                   agents' own spread about their mean: near 1, steps that keep one direction; near
                                   0.5, steps at random; near 0, brains that get no further apart

    python3 research/atlas/keptcard.py [--jobs 2] [--again]
        one file per run in GraphOfLifeRuns/.pilots/atlas/keptcard/, the table in research/atlas/keptcard.json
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

import gol_store  # noqa: E402

MIN_KEPT = 3
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "keptcard")
VERSION = 1


def brains_of(world) -> np.ndarray:
    """Every agent's brain as one row of weights (kept as 16-bit numbers; added up in 32)."""
    keys = sorted(k for k in world.files if k[0] in "Wb" and k[1:].isdigit())
    return np.concatenate([world[k].reshape(world[k].shape[0], -1) for k in keys], axis=1).astype(np.float32)


def alike(brains: np.ndarray) -> Optional[float]:
    """The mean cosine between the brains of two agents, over all pairs."""
    n = len(brains)
    if n < 2:
        return None
    norm = np.linalg.norm(brains, axis=1)
    unit = brains[norm > 0] / norm[norm > 0, None]
    n = len(unit)
    return float((np.linalg.norm(unit.sum(axis=0)) ** 2 - n) / (n * (n - 1))) if n > 1 else None


def card(run_id: str) -> Dict[str, Any]:
    at_all = [at for at in gol_store.archived(run_id) if at > 0]
    out: Dict[str, Any] = {"run": run_id, "kept": len(at_all)}
    if len(at_all) < MIN_KEPT:
        return out
    rows: List[Dict[str, Any]] = []
    means, spreads = [], []
    before = None
    for at in at_all:
        with np.load(os.path.join(gol_store.run_dir(run_id), "archive", f"world_{at:06d}.npz")) as world:
            if "brain_ids" not in world.files or len(world["ids"]) == 0:
                continue
            ids, brain_ids = world["ids"], world["brain_ids"]
            ages = at - world["born_at"]
            brains = brains_of(world)
        mean = brains.mean(axis=0)
        counts = np.unique(brain_ids, return_counts=True)[1]
        row = {"at": int(at), "agents": int(len(ids)), "median_age": float(np.median(ages)), "oldest": int(ages.max()),
               "brains": int(len(counts)), "commonest": float(counts.max() / len(ids)), "alike": alike(brains)}
        if before is not None:
            row["agents_from_before"] = float(np.isin(ids, before[0]).mean())
            row["brains_from_before"] = float(np.isin(brain_ids, before[1]).mean())
        rows.append(row)
        means.append(mean)
        spreads.append(float(np.sqrt(((brains - mean) ** 2).sum(axis=1).mean())))
        before = (ids, brain_ids)
        del brains
    out["rows"] = rows
    if len(rows) < MIN_KEPT:
        return out
    m = np.array(means)
    norms = np.linalg.norm(m, axis=1)
    unit = m / np.where(norms > 0, norms, 1)[:, None]
    cosine = unit @ unit.T
    at = np.array([r["at"] for r in rows])
    held: Dict[int, List[float]] = {}
    distance: Dict[int, List[float]] = {}
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            lag = int(at[b] - at[a])
            held.setdefault(lag, []).append(float(cosine[a, b]))
            distance.setdefault(lag, []).append(float(np.linalg.norm(m[b] - m[a])))
    out["held"] = {lag: float(np.mean(v)) for lag, v in sorted(held.items())}
    out["noise"] = float(1 / m.shape[1] ** 0.5)
    out["weights"] = int(m.shape[1])
    below = [lag for lag, v in out["held"].items() if v < 0.5]
    out["half_life"] = min(below) if below else None
    out["held_first_last"] = float(cosine[0, -1])
    spread = float(np.mean(spreads))
    lags = sorted(distance)
    if len(lags) >= 3 and spread > 0:
        x = np.log(lags)
        y = np.log([max(np.mean(distance[g]) / spread, 1e-12) for g in lags])
        out["exponent"] = float(np.polyfit(x, y, 1)[0])
    out["spread"] = spread
    for key in ("median_age", "alike", "commonest", "agents_from_before", "brains_from_before"):
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key] = float(np.median(values)) if values else None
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
    except Exception as e:  # a damaged kept world: say so in the card, go on with the rest
        got = {"run": run_id, "error": f"{type(e).__name__}: {e}"}
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"version": VERSION, "mtime": os.path.getmtime(meta_path), "card": got}, f)
    return got


def runs() -> List[str]:
    base = gol_store.BASE_DIR
    out = []
    for name in sorted(os.listdir(base)):
        if name.startswith((".", "trial-")) or not os.path.exists(os.path.join(base, name, "meta.json")):
            continue
        if gol_store.load_meta(name).get("status") == "running":
            continue
        if len([a for a in gol_store.archived(name) if a > 0]) >= MIN_KEPT:
            out.append(name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--again", action="store_true")
    a = ap.parse_args()
    names = runs()
    print(f"{len(names)} runs with {MIN_KEPT} kept worlds or more", flush=True)
    cards = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for k, c in enumerate(pool.map(cached, names, [a.again] * len(names))):
            cards.append(c)
            if (k + 1) % 25 == 0:
                print(f"  {k + 1} of {len(names)}", flush=True)
    with open(os.path.join(HERE, "keptcard.json"), "w") as f:
        json.dump({"min_kept": MIN_KEPT, "worlds": cards}, f, indent=0)
    print(f"{sum('held' in c for c in cards)} read, {sum('error' in c for c in cards)} with errors")


if __name__ == "__main__":
    main()
