"""
Test 8 of did-evolution-happen.md, for every run with messages and kept worlds: do the messages mean something?

Step 4 of the plan of 10 December 2026 (research/plan-2026-12-10.md, Track A 5). A code between senders and
listeners needs two things: what an agent writes depends on its situation, and what a listener decides depends
on what it hears. Both are read era by era from the kept worlds, beside the founders (the random brains of the
world kept at iteration 0), which react to their inputs by construction and so set the floor.

In each kept world, AGENTS brains drawn at random are shown SITUATIONS situations of that world (what an agent
drawn at random reads there, as research/atlas/expressed.py asks them):

    listen      the share of situations in which a brain decides differently (the child's share it would give, or
                where its first token goes) when what it hears, the rows `message_from_it` and `message_its_own`,
                is drawn afresh, each bit on with chance one half (the founders, at iteration 0, have heard
                nothing yet, so the world's own rate would tell them nothing)
    deaf        the same with the noise rows drawn afresh (where the world has them): what a brain makes of
                inputs that by construction mean nothing
    speak       how much what a brain writes to itself depends on the situation: over pairs of situations, the
                share of its message bits that differ
    heed        listen over deaf: how much more a brain makes of what it hears than of inputs that mean nothing
                (1 for a brain that treats the two alike, as the founders nearly do); and heed_founders
    listen_gain, speak_gain
                the last kept world's reading over the founders'. Above 1 in both, and rising: a code; near or below
                1: listeners ignore the messages, or the messages are noise

Plays nothing.

    python3 research/atlas/messages.py [--jobs 1] [--again] [--only RUN ...]
        one file per run in GraphOfLifeRuns/.pilots/atlas/messages/, the table in research/atlas/messages.json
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
SITUATIONS = 30
KEPT = 5
CACHE = os.path.join(gol_store.BASE_DIR, ".pilots", "atlas", "messages")
VERSION = 2


def redrawn(asked: List[Dict[str, Any]], rows: List[slice], rng: np.random.RandomState) -> List[Dict[str, Any]]:
    """The situations with the bits of `rows` drawn afresh, each on with chance one half."""
    rate = 0.5
    out = []
    for p in asked:
        X = p["X"].copy()
        for r in rows:
            X[r] = (rng.random_sample(X[r].shape) < rate).astype(X.dtype)
        out.append({**p, "X": X})
    return out


def era_reading(run_id: str, at: int, cfg: Any, seed: int) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    world, _, _ = probe.world_at(run_id, at)
    world.rng = np.random.RandomState(seed + 1)
    layout = cfg.input_layout()
    heard = [slice(*layout[k][:2]) for k in ("message_from_it", "message_its_own")]
    noise = [slice(*layout["noise"][:2])] if cfg.random_input_amount else []
    ids = sorted(u for u, b in world.brains.items() if b.brain_id < GraphOfLife.STRATEGY_BASE)
    if not ids:
        return {"at": at, "agents": 0}
    brains = [world.brains[int(u)] for u in rng.choice(ids, size=min(AGENTS, len(ids)), replace=False)]
    asked = situations(world, SITUATIONS, rng)
    heads = GraphOfLife.build_heads(cfg)
    start, m = heads["MESSAGE_START"], cfg.message_amount
    other, quiet = redrawn(asked, heard, rng), redrawn(asked, noise, rng) if noise else None
    listen, deaf, speak = [], [], []
    for brain in brains:
        real = decisions(brain, asked, heads, cfg)
        listen.append(float((real != decisions(brain, other, heads, cfg)).any(axis=1).mean()))
        if quiet is not None:
            deaf.append(float((real != decisions(brain, quiet, heads, cfg)).any(axis=1).mean()))
        said = np.array([world.kind.speak(brain.forward(p["X"])[start:start + m, :])[:, 0] for p in asked])
        # Over every pair of situations, the share of bits that differ: 2 p (1 - p) a bit, averaged.
        p_on = (said > 0).mean(axis=0)
        speak.append(float(np.mean(2 * p_on * (1 - p_on))))
    return {"at": at, "agents": len(brains), "listen": float(np.mean(listen)),
            "deaf": float(np.mean(deaf)) if deaf else None, "speak": float(np.mean(speak))}


def card(run_id: str) -> Dict[str, Any]:
    cfg = probe.config(run_id)
    if cfg.message_amount <= 0 or not cfg.exchange_messages:
        return {"run": run_id, "skipped": "no messages"}
    if cfg.proto:
        return {"run": run_id, "skipped": "the prototype's brain"}
    every = gol_store.archived(run_id)
    if 0 not in every or not any(a > 0 for a in every):
        return {"run": run_id, "skipped": "no founders kept, or nothing after"}
    later = [a for a in every if a > 0]
    if len(later) > KEPT:
        later = [later[i] for i in np.linspace(0, len(later) - 1, KEPT).round().astype(int)]
    eras = [era_reading(run_id, at, cfg, 2000 + k) for k, at in enumerate([0] + later)]
    out: Dict[str, Any] = {"run": run_id, "eras": eras}
    first, last = eras[0], eras[-1]
    if first.get("agents") and last.get("agents"):
        for key in ("listen", "speak"):
            out[key + "_gain"] = last[key] / first[key] if first[key] > 0 else None
            out[key] = last[key]
        out["deaf"] = last.get("deaf")
        if last.get("deaf") and first.get("deaf"):
            out["heed"], out["heed_founders"] = last["listen"] / last["deaf"], first["listen"] / first["deaf"]
        # Whether listening keeps rising: the share of steps between kept worlds after the founders in which it rose.
        steps = [b["listen"] - a["listen"] for a, b in zip(eras[1:], eras[2:]) if a.get("agents") and b.get("agents")]
        out["listen_rises"] = float(np.mean([s > 0 for s in steps])) if steps else None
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
        with open(os.path.join(HERE, "messages.json"), "w") as f:
            json.dump({"agents": AGENTS, "situations": SITUATIONS, "worlds": cards}, f, indent=0)
    got = [c for c in cards if c.get("listen_gain") is not None]
    print(f"{len(got)} read, {sum('skipped' in c for c in cards)} skipped, {sum('error' in c for c in cards)} with "
          f"errors")


if __name__ == "__main__":
    main()
