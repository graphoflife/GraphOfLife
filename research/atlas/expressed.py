"""
Test 5 of did-evolution-happen.md, for every run with kept worlds: silent and expressed changes.

Step 4 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A 5). Most changes to a brain's numbers
change nothing it does. Is behaviour pushed somewhere, held in place, or left to drift?

In each kept world after the first, a genotype alive beside the genotype it changed from (its parent_brain_id) is
one change that lasted at least until then. The two brains are shown the same situations of that world (what an
agent drawn at random reads there, and the tokens it holds, as research/efficient/probe.py asks them), and what
each decides is compared: the child's share it would give and where its first token goes. Beside each lasting
change, MUTANTS fresh changes of the same parent by the world's own mutation, made for sure, are compared the same
way: what chance alone makes of a change.

    lasting         over the lasting changes, the share of situations where child and parent decide differently
    by_chance       the same over the fresh changes
    ratio           lasting / by_chance. Below 1: changes that alter behaviour last less often than chance makes
                    them, so behaviour is held in place; near 1: behaviour drifts; above 1: new behaviour is
                    favoured
    expressed       the share of lasting changes that alter anything at all, and its chance (expressed_by_chance)
    spread_ratio, single_ratio
                    the ratio over changes carried by two agents or more, which were copied and so lasted through
                    selection, and over changes carried by one, most of them a game or two old. A parent alive
                    beside its child is mostly a change just made, which selection has hardly seen, so the
                    spread changes are where it shows: below the single ones, behaviour is held in place

In a run played on from another run's world, only the changes made in the run itself are read (11 December 2026;
before, the world it began with was read too, whose changes the other run's mutation had made: in Experiment 57,
changes of some 1,400 numbers against fresh ones of 10, read as a ratio of 18 to 24).

Left out: worlds that mix at birth (a mix and a change have the same parent there), rules written by hand (they
never change), and the pilots' growing brains. A run is read over up to KEPT of its kept worlds, spread evenly.
Plays nothing.

    python3 research/atlas/expressed.py [--jobs 1] [--again] [--only RUN ...]
        one file per run in GraphOfLifeRuns/.pilots/atlas/expressed/, the table in research/atlas/expressed.json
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

import numpy as np  # noqa: E402

import gol_store  # noqa: E402
import GraphOfLife  # noqa: E402
import probe  # noqa: E402
from gol_config import SimConfig  # noqa: E402

PAIRS = 60          # lasting changes read in a kept world, at most
SITUATIONS = 40     # situations each pair is shown
MUTANTS = 4         # fresh changes of each parent
KEPT = 5            # kept worlds read in a run, at most
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "expressed")
VERSION = 3


def situations(world: Any, count: int, rng: np.random.RandomState) -> List[Dict[str, Any]]:
    """What `count` agents drawn at random read in the world, and the tokens each holds (probe.probes)."""
    f = world._precompute_features()
    ids = sorted(u for u in world.G.nodes() if world.tokens.get(u, 0) >= 1)
    out = []
    for u in rng.choice(ids, size=min(count, len(ids)), replace=False):
        u = int(u)
        X = world._inputs(u, [u] + list(f[1][u]), f[0], f[2], f[3], f[4], f[5])
        out.append({"X": X, "tokens": int(world.tokens[u])})
    return out


def decisions(brain: Any, asked: List[Dict[str, Any]], heads: Dict[str, Any], cfg: SimConfig) -> np.ndarray:
    """What a brain decides in each situation: (situations, 2) of the child's tokens and the first stake's place."""
    out = np.zeros((len(asked), 2), dtype=np.int64)
    for j, p in enumerate(asked):
        Y = brain.forward(p["X"])
        frac = Y[heads["REPRO_FRACTION"], :].mean(axis=1)
        va, vb = max(0.0, float(frac[0])), max(0.0, float(frac[1]))
        share = va / (va + vb) if va + vb > 0 else 0.5
        tokens = int(np.floor(share * p["tokens"]))
        out[j] = (tokens if tokens >= cfg.min_child else 0, int(np.argmax(Y[heads["BLOTTO"], :])))
    return out


def differ(a: np.ndarray, b: np.ndarray) -> float:
    """The share of situations in which two brains decide differently."""
    return float((a != b).any(axis=1).mean())


def readable(cfg: SimConfig) -> bool:
    return not cfg.mix_at_birth and not (cfg.proto or {}).get("grow")


def world_reading(run_id: str, at: int, cfg: SimConfig, seed: int, born_after: int = -1) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    world, _, _ = probe.world_at(run_id, at)
    world.rng = np.random.RandomState(seed + 1)             # the noise inputs, the same for every brain
    by_id = {b.brain_id: b for b in world.brains.values() if b.brain_id < GraphOfLife.STRATEGY_BASE}
    carriers: Dict[int, int] = {}
    for b in world.brains.values():
        carriers[b.brain_id] = carriers.get(b.brain_id, 0) + 1
    pairs = sorted((p, c) for c, b in by_id.items()
                   if (p := b.parent_brain_id) in by_id and p != c and c > born_after)
    if not pairs:
        return {"at": at, "pairs": 0}
    # Half of the pairs among the changes that spread, where there are so many, and the rest among the others.
    spread = [x for x in pairs if carriers[x[1]] >= 2]
    single = [x for x in pairs if carriers[x[1]] < 2]
    take = lambda xs, n: [xs[i] for i in sorted(rng.choice(len(xs), n, replace=False))] if len(xs) > n else xs
    spread = take(spread, max(PAIRS // 2, PAIRS - len(single)))
    pairs = spread + take(single, PAIRS - len(spread))
    asked = situations(world, SITUATIONS, rng)
    heads = GraphOfLife.build_heads(cfg)
    rows = []
    for parent, child in pairs:
        before = decisions(by_id[parent], asked, heads, cfg)
        chance = [differ(before, decisions(probe.mutant(by_id[parent], cfg, rng), asked, heads, cfg))
                  for _ in range(MUTANTS)]
        rows.append((differ(before, decisions(by_id[child], asked, heads, cfg)), float(np.mean(chance)),
                     float(np.mean(np.array(chance) > 0)), carriers[child] >= 2))
    lasting, chance, chance_expressed, spreads = (np.array(c) for c in zip(*rows))

    def ratio(mask: np.ndarray) -> Any:
        return float(lasting[mask].mean() / chance[mask].mean()) if mask.any() and chance[mask].mean() > 0 else None

    return {"at": at, "pairs": len(pairs), "spread_pairs": int(spreads.sum()),
            "lasting": float(lasting.mean()), "by_chance": float(chance.mean()),
            "expressed": float((lasting > 0).mean()), "expressed_by_chance": float(chance_expressed.mean()),
            "spread_ratio": ratio(spreads), "single_ratio": ratio(~spreads)}


def card(run_id: str) -> Dict[str, Any]:
    cfg = probe.config(run_id)
    if not readable(cfg):
        return {"run": run_id, "skipped": "mixes at birth" if cfg.mix_at_birth else "grows its brains"}
    # A run played on from another run's world (Experiments 50, 57, 60, 63 and others) keeps that world as its
    # first, with changes made under the other run's mutation: only the changes made in this run are compared
    # with this run's mutation (brain ids only grow, so those born after the largest id of the world it began with).
    start = ((gol_store.load_meta(run_id).get("lab") or {}).get("from") or {}).get("at", 0)
    born_after = -1
    if start:
        first, _, _ = probe.world_at(run_id, start)
        born_after = max(b.brain_id for b in first.brains.values() if b.brain_id < GraphOfLife.STRATEGY_BASE)
    kept = [a for a in gol_store.archived(run_id) if a > start]
    if len(kept) > KEPT:
        kept = [kept[i] for i in np.linspace(0, len(kept) - 1, KEPT).round().astype(int)]
    worlds = [world_reading(run_id, at, cfg, 1000 + k, born_after) for k, at in enumerate(kept)]
    read = [w for w in worlds if w["pairs"]]
    out: Dict[str, Any] = {"run": run_id, "worlds": worlds, "pairs": sum(w["pairs"] for w in worlds)}
    if read:
        weight = np.array([w["pairs"] for w in read], dtype=float)
        for key in ("lasting", "by_chance", "expressed", "expressed_by_chance"):
            out[key] = float(np.average([w[key] for w in read], weights=weight))
        out["ratio"] = out["lasting"] / out["by_chance"] if out["by_chance"] > 0 else None
        for key, n in (("spread_ratio", "spread_pairs"), ("single_ratio", None)):
            have = [(w[key], w["spread_pairs"] if n else w["pairs"] - w["spread_pairs"]) for w in read
                    if w.get(key) is not None]
            out[key] = float(np.average([v for v, _ in have], weights=[k for _, k in have])) if have else None
        out["spread_pairs"] = sum(w.get("spread_pairs", 0) for w in worlds)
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


def runs() -> List[str]:
    base = gol_store.BASE_DIR
    out = []
    for name in sorted(os.listdir(base)):
        if name.startswith((".", "trial-")) or not os.path.exists(os.path.join(base, name, "meta.json")):
            continue
        if gol_store.load_meta(name).get("status") == "running":
            continue
        if any(a > 0 for a in gol_store.archived(name)):
            out.append(name)
    return out


def main() -> None:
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
                print(f"  {k + 1} of {len(names)}" + (f": {json.dumps(c)[:400]}" if a.only else ""), flush=True)
    if not a.only:
        with open(os.path.join(HERE, "expressed.json"), "w") as f:
            json.dump({"pairs": PAIRS, "situations": SITUATIONS, "mutants": MUTANTS, "worlds": cards}, f, indent=0)
    got = [c for c in cards if c.get("ratio") is not None]
    print(f"{len(got)} read, {sum('skipped' in c for c in cards)} skipped, {sum('error' in c for c in cards)} with "
          f"errors; ratio median {np.median([c['ratio'] for c in got]) if got else float('nan'):.3f}")


if __name__ == "__main__":
    main()
