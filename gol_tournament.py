#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-time tournaments: are the brains of a later moment better than those of
an earlier one?

This is the yardstick of the book's Part V. A world that keeps evolving keeps
producing brains that beat their own ancestors; a world that has stopped
produces brains that only tie with them. Nothing inside one moment can tell
the two apart — a statistic that settles may be a world that is finished or a
world in a Red Queen race that keeps it in place — so the brains of two moments
are made to play each other.

**A contest.** The world as it stood at one archived moment — its graph, its
tokens, its ages — is given brains drawn from two eras, A and B: every agent
tosses a coin and gets a brain drawn at random from A's agents or from B's.
Messages in flight are cleared, so neither side is primed. The world then
plays `T` iterations under its own rules, but with every mutation switched
off, so no brain can change and every copy keeps its era's label. (In a world
whose brains are mixed at birth, a newborn's brain is new all the same, part
its parent's and part a neighbour's; it counts for its parent's era.) The
score of B is the share of agents carrying a B brain at the end: 0.5 is a tie,
above it B spreads better than A.

**A tournament** plays every pair of eras, on both eras' worlds (an era plays
at home once and away once), with a few coins each. **Ratings** read the
scores as Bradley–Terry odds — the score of B against A is taken as the chance
that a B brain beats an A brain, so logit(score) = r_B - r_A — and fit one
rating per era by least squares, the first era pinned at 0. Shown in Elo
points: +200 means the later era's brains win about three contests in four
against the first era's.

The eras come from the run's archive (gol_store.archived), which a run keeps
when it is made with `archive_every`.

    python3 gol_tournament.py RUN_ID [--eras 0,100,500] [--T 20] [--coins 2] [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Brain ids at or above this are B's; below, A's. Ids only ever name genotypes
#: and no mutation happens in a contest, so a copy keeps its era's id.
LABEL_B = 1_000_000_000


def halves(state: Dict[str, np.ndarray], rng: np.random.RandomState) -> np.ndarray:
    """
    Which agents of `state` take era B's brains in a patch contest: a region
    grown breadth-first from an agent drawn at random until it holds half of
    them, so that each era starts as one piece of the world, kin beside kin. A
    coin for every agent breaks up any group that needs its own kind around it
    (a raider needed about a hundred together); this keeps such groups whole.
    A world in pieces, where no region from the start reaches half, fills the
    rest at random.
    """
    n = len(state["ids"])
    near: List[List[int]] = [[] for _ in range(n)]
    for a, b in state["edges"].tolist():
        near[a].append(b)
        near[b].append(a)
    want = n // 2
    in_b = np.zeros(n, dtype=bool)
    if want:
        start = int(rng.randint(n))
        in_b[start] = True
        queue, count, head = [start], 1, 0
        while head < len(queue) and count < want:
            for y in sorted(near[queue[head]]):
                if not in_b[y] and count < want:
                    in_b[y] = True
                    queue.append(y)
                    count += 1
            head += 1
        if count < want:
            in_b[rng.choice(np.flatnonzero(~in_b), want - count, replace=False)] = True
    return in_b


def mixed(state: Dict[str, np.ndarray], A: Dict[str, np.ndarray], B: Dict[str, np.ndarray],
          message_amount: int, rng: np.random.RandomState, plant: str = "coin") -> Dict[str, np.ndarray]:
    """`state`'s world with every agent given a brain drawn from era A or era B, dealt as `plant` says."""
    n = len(state["ids"])
    layers = int(state["n_layers"][0])
    from_b = halves(state, rng) if plant == "patch" else rng.random_sample(n) < 0.5
    pick_a = rng.randint(0, len(A["ids"]), size=n)
    pick_b = rng.randint(0, len(B["ids"]), size=n)
    blob = dict(state)
    for i in range(layers):
        for name in (f"W{i}", f"b{i}"):
            blob[name] = np.where(from_b.reshape((n,) + (1,) * (state[name].ndim - 1)),
                                  B[name][pick_b], A[name][pick_a])
    blob["brain_ids"] = np.where(from_b, LABEL_B + pick_b, pick_a).astype(np.int64)
    if "tags" in state:
        # Under pool = family a brain takes its family to its new agent, and the
        # eras' families are kept apart: one era never pools stakes with the other.
        blob["tags"] = np.where(from_b, LABEL_B + B["tags"][pick_b], A["tags"][pick_a]).astype(np.int64)
    blob["parent_brain_ids"] = np.full(n, -1, dtype=np.int64)
    blob["msg_to"] = np.zeros(0, dtype=np.int64)
    blob["msg_from"] = np.zeros(0, dtype=np.int64)
    blob["msg_values"] = np.zeros((0, message_amount), dtype=np.float64)
    return blob


def died_out(frames: Sequence[Dict[str, Any]]) -> bool:
    """
    Whether the world emptied in the iteration these frames are of. The engine
    then starts it again with one new agent holding every token (its cleanup
    says `resurrected`), so a world that has died out is never seen empty.
    """
    return any(frame["cleanup"].get("resurrected") for frame in frames)


def contest(config: Dict[str, Any], state: Dict[str, np.ndarray], A: Dict[str, np.ndarray],
            B: Dict[str, np.ndarray], T: int, seed: int,
            on_step: Optional[Callable[[Any, int], bool]] = None, plant: str = "coin") -> Dict[str, Any]:
    """
    One contest: B's share of the agents (and of the tokens) after T iterations,
    the two eras' brains dealt by a coin for every agent or as one region each
    (`plant`, see halves). `on_step(world, t)` is told after each iteration, and
    a True from it ends the contest there with no result (None), as the lab's
    trials are stopped.

    B's share after every iteration is kept too (`shares`). A contest is
    decided once one side has no agent left: no brain can change and every copy
    keeps its side, so that side can never come back, and the contest ends
    there with the result it would have had at T (unless the whole world would
    have died out before T, which leaves no result). A world that dies out
    has no winner either: the engine starts an emptied world again with one
    new agent, which is of neither era, and such a contest has no result
    (`share` None, `agents` 0). In round 3's worlds more than
    half of all contests are decided before T (Experiment 45), and every
    iteration after that was play that could change nothing. `agents` is then
    the count when it was decided, and `shares` is shorter than T.
    """
    from gol_config import SimConfig
    from GraphOfLife import GraphOfLife

    cfg = SimConfig.from_dict(config)
    if cfg.islands:
        raise ValueError("a contest deals a brain to every node: not in a world of agent islands, "
                         "whose nodes share their island's brain")
    cfg.mutation_probability = 0.0
    cfg.extinction_threshold = 0
    rng = np.random.RandomState(seed)
    world = GraphOfLife.from_checkpoint(mixed(state, A, B, cfg.message_amount, rng, plant), cfg)
    world.rng = np.random.RandomState(seed + 1)
    # A brain mixed at birth (mix_at_birth) is new even without mutation, and draws
    # a fresh id, below LABEL_B whatever its side: it is of its parent's side, so
    # that is noted as it is made. The world plays exactly as it would without.
    side: Dict[int, bool] = {}
    mix = world._mixed_brain

    def mixed_brain(brain, mate):
        child = mix(brain, mate)
        if child.brain_id != brain.brain_id:
            side[child.brain_id] = side.get(brain.brain_id, brain.brain_id >= LABEL_B)
        return child

    world._mixed_brain = mixed_brain

    def b_side(ids: List[int]) -> np.ndarray:
        return np.array([side.get(b, b >= LABEL_B) for b in (world.brains[u].brain_id for u in ids)], dtype=bool)

    ids = list(world.G.nodes())
    shares: List[float] = []
    for t in range(1, T + 1):
        frames = world.step(record_decisions=False)
        if on_step is not None and on_step(world, t):
            return None
        ids = list(world.G.nodes())
        if not ids or died_out(frames):
            return {"share": None, "tokens": None, "agents": 0, "shares": shares}
        share = float(b_side(ids).mean())
        shares.append(round(share, 4))
        if share in (0.0, 1.0):
            break
    is_b = b_side(ids)
    held = np.array([world.tokens[u] for u in ids], dtype=float)
    return {"share": float(is_b.mean()),
            "tokens": float(held[is_b].sum() / max(1.0, held.sum())),
            "agents": len(ids), "shares": shares}


# ----------------------------------------------------------------------------
# An assay: many marked lines in one short contest
# ----------------------------------------------------------------------------

def nudged(brain: Any, k: int, rng: np.random.RandomState) -> None:
    """Change exactly k of a brain's numbers in place, as the engine's mutation_numbers does (Brain.nudge)."""
    brain.nudge(k, rng)


def assay(config: Dict[str, Any], state: Dict[str, np.ndarray], T: int, seed: int, operator: Any,
          mutants: int, controls: int, on_step: Optional[Callable[[Any, int], bool]] = None,
          world_seed: Optional[int] = None, swap: Optional[int] = None) -> Dict[str, Any]:
    """
    How well do mutants do, beside agents left as they were? `mutants` and
    `controls` agents of a kept world are drawn at random, each a **site**.
    Every site's brain gets a mark of its own (an id above LABEL_B). A mutant
    site's brain is first changed once: by the engine's own mutation
    (`operator` "engine"), or in exactly so many of its numbers (`operator` a
    number, see nudged). A control site's brain is only marked. Then the world
    plays T iterations with every mutation off, so every copy keeps its mark,
    and the agents carrying each mark are counted after every iteration.

    A site's result is its count at the end: 1 is a line that held its place,
    0 one that died out, more one that spread. Mutants and controls play in
    the same world at the same time, so their counts compare directly. The
    engine never reads a brain's id (with pools off), so a world whose sites
    are all controls plays exactly as the kept world would with mutation off.

    Is a line's success in its brain, in its place, or luck? The sites and
    the mutants follow from `seed` alone, so assays that share it mark the
    same agents. `world_seed` then gives the play its own chance (it is seed +
    1 without one): the same sites played again with other luck. `swap`, a
    seed of its own, first moves the marked brains among the sites, each site
    getting another site's brain (`brain_of` says whose) with the site's own
    tokens and links: the same brains played again in other places.

    Not for worlds that mix brains at birth (a child would be half another
    line's) or that pool stakes by genotype or family (a mark would change who
    pools): refused. A world that dies out leaves no result.
    """
    import dataclasses
    from gol_config import SimConfig
    from GraphOfLife import GraphOfLife

    cfg = SimConfig.from_dict(config)
    if cfg.mix_at_birth or cfg.pool != "off" or cfg.islands:
        raise ValueError("an assay marks single lines: not in a world that mixes brains at birth, pools stakes "
                         "or has agent islands")
    if not (operator == "engine" or (isinstance(operator, int) and not isinstance(operator, bool) and operator >= 1)):
        raise ValueError(f"an assay's operator is \"engine\" or how many numbers to change, not {operator!r}")
    played = dataclasses.replace(cfg, mutation_probability=0.0, extinction_threshold=0)
    rng = np.random.RandomState(seed)
    world = GraphOfLife.from_checkpoint(dict(state), played)
    alive = sorted(u for u in world.G.nodes() if world.tokens.get(u, 0) >= 1)
    if len(alive) < mutants + controls:
        raise ValueError(f"the world has {len(alive)} agents with a token, fewer than the {mutants + controls} sites asked for")
    sites = [int(u) for u in rng.choice(alive, size=mutants + controls, replace=False)]
    once = dataclasses.replace(cfg, mutation_probability=1.0)
    marks: Dict[int, int] = {}
    start = []
    # Under swap, site j plays the brain of site brain_of[j]: a random order with nobody left in place.
    brain_of = list(range(len(sites)))
    if swap is not None and len(sites) > 1:
        order = np.random.RandomState(swap).permutation(len(sites))
        for here, there in zip(order, np.roll(order, 1)):
            brain_of[int(here)] = int(there)
    own = [world.brains[u] for u in sites]
    for j, u in enumerate(sites):
        brain = own[brain_of[j]].copy()
        if j < mutants:
            if operator == "engine":
                brain.cfg = once
                brain.mutate(0, rng)
            else:
                nudged(brain, int(operator), rng)
        brain.cfg = played
        brain.brain_id = LABEL_B + j
        brain.parent_brain_id = -1
        world.brains[u] = brain
        marks[LABEL_B + j] = j
        start.append({"mutant": j < mutants, "tokens": int(world.tokens[u]), "links": int(world.G.degree[u]),
                      **({"brain_of": brain_of[j]} if swap is not None else {})})
    world.rng = np.random.RandomState(seed + 1 if world_seed is None else world_seed)

    counts = np.zeros((T + 1, len(sites)), dtype=np.int64)
    counts[0] = 1
    agents = [world.G.number_of_nodes()]
    for t in range(1, T + 1):
        frames = world.step(record_decisions=False)
        if on_step is not None and on_step(world, t):
            return None
        if died_out(frames):
            return {"sites": None, "agents": 0}
        for u in world.G.nodes():
            j = marks.get(world.brains[u].brain_id)
            if j is not None:
                counts[t, j] += 1
        agents.append(world.G.number_of_nodes())
    held = np.zeros(len(sites), dtype=np.int64)
    for u in world.G.nodes():
        j = marks.get(world.brains[u].brain_id)
        if j is not None:
            held[j] += int(world.tokens[u])
    every = max(1, T // 10)
    return {"sites": [{**start[j], "count": int(counts[T, j]), "held": int(held[j]),
                       "series": [int(c) for c in counts[::every, j]]} for j in range(len(sites))],
            "every": every, "agents": agents[-1], "agents_at_start": agents[0]}


def _play_one(task: Tuple[str, int, int, int, int, int]) -> Dict[str, Any]:
    import gol_store as store
    run_id, home, a, b, T, seed = task
    config = store.load_meta(run_id)["config"]
    result = contest(config, store.load_archive(run_id, home), store.load_archive(run_id, a),
                     store.load_archive(run_id, b), T, seed)
    return {"home": home, "a": a, "b": b, "seed": seed, **result}


def pairs(eras: Sequence[int], against: str = "all") -> List[Tuple[int, int]]:
    """Which eras play: every pair, each against the first, or each against the one before."""
    out = []
    for j, b in enumerate(eras):
        for i, a in enumerate(eras[:j]):
            if (against == "all" or (against == "first" and i == 0)
                    or (against == "previous" and i == j - 1)):
                out.append((a, b))
    return out


def play(run_id: str, eras: Optional[Sequence[int]] = None, T: int = 20, coins: int = 2,
         against: str = "all", jobs: int = 1) -> Dict[str, Any]:
    """A whole tournament on one run's archive: every contest, and the ratings."""
    import gol_store as store
    eras = sorted(eras if eras is not None else store.archived(run_id))
    tasks = [(run_id, home, a, b, T, 1000 * k + 17)
             for a, b in pairs(eras, against) for home in (a, b) for k in range(coins)]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_play_one, tasks))
    else:
        results = [_play_one(t) for t in tasks]
    elo, residual = ratings(eras, results)
    return {"run": run_id, "eras": eras, "T": T, "coins": coins, "against": against,
            "contests": results, "elo": elo, "residual": residual}


def ratings(eras: Sequence[int], results: Sequence[Dict[str, Any]],
            clip: float = 0.02) -> Tuple[List[float], float]:
    """
    One Elo rating per era, the first at 0, from every contest's score.

    A score is clipped away from 0 and 1 before its logit is taken: a contest
    one side won outright says the odds are long, not infinite.
    """
    index = {e: i for i, e in enumerate(eras)}
    rows, logits = [], []
    for r in results:
        if r.get("share") is None or r["a"] not in index or r["b"] not in index:
            continue
        p = min(1 - clip, max(clip, r["share"]))
        row = np.zeros(len(eras))
        row[index[r["b"]]] += 1
        row[index[r["a"]]] -= 1
        rows.append(row)
        logits.append(np.log(p / (1 - p)))
    if not rows:
        return [0.0] * len(eras), float("nan")
    X = np.array(rows)[:, 1:]
    y = np.array(logits)
    fit, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = np.concatenate([[0.0], fit])
    residual = float(np.sqrt(np.mean((y - X @ fit) ** 2)))
    return [float(v) for v in r * 400 / np.log(10)], residual


def dominance(eras: Sequence[int], results: Sequence[Dict[str, Any]],
              margin: float = 0.55) -> List[int]:
    """
    The eras that beat every champion before them — Stanley and
    Miikkulainen's dominance tournament, read off contests already played.

    The founders are the first champion. Each later era, in order, joins the
    champions if its mean score against every one of them is above `margin`.
    The number of champions by an iteration can only rise, and rises once for
    every era that is better than all the best of its past: a count of the
    innovations that lasted, which drift alone does not raise. Returns the
    champions' eras.
    """
    pairs: Dict[Tuple[int, int], List[float]] = {}
    for r in results:
        if r.get("share") is not None:
            pairs.setdefault((r["a"], r["b"]), []).append(r["share"])
    champions = [eras[0]]
    for era in eras[1:]:
        scores = [float(np.mean(pairs[(c, era)])) for c in champions if (c, era) in pairs]
        if len(scores) == len(champions) and all(s > margin for s in scores):
            champions.append(era)
    return champions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--eras", default="")
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--coins", type=int, default=2)
    ap.add_argument("--against", default="all", choices=("all", "first", "previous"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    eras = [int(x) for x in a.eras.split(",")] if a.eras else None
    out = play(a.run, eras, a.T, a.coins, a.against, a.jobs)
    for era, elo in zip(out["eras"], out["elo"]):
        print(f"{era:7d}  {elo:+7.0f}")
    print(f"(residual {out['residual']:.2f} in logits)")
    print(json.dumps({k: v for k, v in out.items() if k != "contests"}))


if __name__ == "__main__":
    main()
