#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One trial, run by one process of the lab, on the frozen engine beside it.

    python3 -B <snapshot>/gol_trial.py TRIAL_ID --until T [--spec JSON]

A trial is short, and starts from a world another simulation kept: a lab run
in its archive, or a pilot of the engine's own rules in its checkpoint
(`pilot:<batch>/<world>`, gol_store.kept_world):

  contest    the world of one era, its agents given brains drawn by coin from
             two eras, with mutation off (gol_tournament.contest); its result
             is the later era's share of the agents after T iterations. Either
             era's brains may be those another run kept (`a_run`, `b_run`)
  invasion   the world of one era, a patch of it given a strategy written by
             hand (gol_strategies.plant), after the whole world was given
             another strategy and left to settle if the trial says so, under
             the run's rules or with some of them changed for the trial
             (`rules`); its result is the strategy's agents and tokens, and the
             world's agents, links and richest holding, after every iteration.
             It ends when the strategy is gone, unless it says `play_on`. With
             `evolve`, the strategy is planted as an ordinary brain that
             copies and changes, and its whole line is counted (`Line`)
  ecology    the world of one era, every agent dealt one of many strategies
             written by hand in equal numbers (gol_strategies.deal), under
             the run's rules or with some changed (`rules`); its result is
             every strategy's agents and tokens every tenth iteration, until
             one is left unless it says `play_on`
  sequel     the world of one era played on with its own mutations and a seed
             of its own, under the run's rules or with some of them changed
             for the trial (`rules`): what would have come next, another time.
             Its result is the world's agents, links and richest holding
             after every iteration, and the agents and tokens of one line of
             brains if the trial names its brains at that era (`line`)
  assay      the world of one era, some of its agents' brains changed once
             and marked, as many more only marked, with mutation off
             (gol_tournament.assay); its result is how many agents carry
             each mark after T iterations

The command line is the worker's (gol_worker.py), so the lab starts either the
same way. A trial keeps no frames. Its run folder holds its settings, how far
it has got, and at the end `result.json`, and its metadata reaches its last
iteration only once that is written, so the lab counts a trial as done exactly
when it has a result. Stopped on the way — the lab pausing — it leaves no
result and starts again from its beginning next time: a trial is minutes long.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np            # noqa: E402

import gol_store as store     # noqa: E402
import gol_strategies         # noqa: E402
import gol_tournament         # noqa: E402
import GraphOfLife      # noqa: E402
from gol_config import SimConfig   # noqa: E402
from gol_worker import EXIT_REFUSED, environment   # noqa: E402

#: How often a trial says how far it has got.
EVERY = 10


def contest(trial: Dict[str, Any], stop: Callable[[Any, int], bool]) -> Optional[Dict[str, Any]]:
    # The world and its rules are the run's; either era's brains may be another run's (`a_run`, `b_run`),
    # so that brains two runs made are played against each other in the world of one of them.
    source = trial["run"]
    return gol_tournament.contest(store.source_config(source), store.kept_world(source, trial["home"]),
                                  store.kept_world(trial.get("a_run", source), trial["a"]),
                                  store.kept_world(trial.get("b_run", source), trial["b"]),
                                  int(trial["T"]), int(trial["seed"]), on_step=stop,
                                  plant=trial.get("plant", "coin"))


def invasion(trial: Dict[str, Any], stop: Callable[[Any, int], bool]) -> Optional[Dict[str, Any]]:
    """Chapter 51's invasion test, with the patch's strategy counted after every iteration."""
    cfg = SimConfig.from_dict({**store.source_config(trial["run"]), **trial.get("rules", {})})
    cfg.extinction_threshold = 0
    world = GraphOfLife.GraphOfLife.from_checkpoint(store.kept_world(trial["run"], int(trial["era"])), cfg)
    world.rng = np.random.RandomState(int(trial["place"]))
    background = trial.get("background")
    if background:
        gol_strategies.fill(world, background)
        for t in range(int(trial.get("settle", 0))):
            if gol_tournament.died_out(world.step(record_decisions=False)):
                return {"series": [], "patch": 0, "died_settling": t + 1}
    patch = gol_strategies.plant(world, trial["strategy"], float(trial["size"]), int(trial["place"]))
    mark = gol_strategies.STRATEGY_IDS[trial["strategy"]]
    line = Line(world, patch, trial) if trial.get("evolve") else None
    series: List[Dict[str, int]] = []
    for t in range(int(trial["T"]) + 1):
        if t:
            dead = gol_tournament.died_out(world.step(record_decisions=False))
            if stop(world, t):
                return None
            if dead:
                # The world emptied and the engine started it again with one new agent: nobody is left.
                series.append({"t": t, "agents": 0, "links": 0, "mine": 0, "tokens": 0, "richest": 0})
                break
        ids = list(world.G.nodes())
        if line is not None:
            line.follow()
            mine = [u for u in ids if world.brains[u].brain_id in line.ids]
        else:
            mine = [u for u in ids if world.brains[u].brain_id == mark]
        row = {"t": t, "agents": len(ids), "links": world.G.number_of_edges(), "mine": len(mine),
               "tokens": int(sum(world.tokens[u] for u in mine)),
               "richest": int(max(world.tokens[u] for u in ids)) if ids else 0}
        if line is not None and (t % line.every == 0 or t == int(trial["T"])):
            row.update(line.read(mine))
        series.append(row)
        if not ids or not (mine or trial.get("play_on")):
            break
    out = {"series": series, "patch": len(patch)}
    if line is not None:
        out["situations"] = len(line.asked)
    return out


class Line:
    """
    A planted strategy that evolves (`evolve` in an invasion trial): the patch is given, in place of the
    frozen strategy, an ordinary brain with the strategy's weights (a brain set by hand, or for `resident` the
    resident's), one new genotype shared by the patch, which then copies and changes as every brain does. Its
    line is every genotype descending from it, followed after each phase: a genotype made in a phase comes
    from one alive when the phase began, so none is missed. Every `every` iterations (`read_every`, 50 when not
    given) it reads how many genotypes the line holds, and how far they still decide as the planted brain did:
    in `situations` situations (200 when not given) drawn from the world at planting, each genotype's
    child share and first stake's place, as research/atlas/expressed.decisions asks them; agreement is the
    share of situations in which a genotype decides as the planted brain, averaged over the line's agents.
    """

    def __init__(self, world: Any, patch: List[int], trial: Dict[str, Any]) -> None:
        self.world = world
        self.every = int(trial.get("read_every", 50))
        planted = world.brains[patch[0]]
        first = (planted.frozen if getattr(planted, "frozen", None) is not None else planted).copy()
        first.brain_id, first.parent_brain_id = world.next_brain_id, -1
        world.next_brain_id += 1
        for u in patch:
            world.brains[u] = first.copy()
        self.ids = {first.brain_id}
        self.heads = GraphOfLife.build_heads(world.cfg)
        rng = np.random.RandomState(7000 + int(trial["place"]))
        world_rng, world.rng = world.rng, np.random.RandomState(int(trial["place"]) + 1)
        f = world._precompute_features()
        holders = sorted(u for u in world.G.nodes() if world.tokens.get(u, 0) >= 1)
        count = min(int(trial.get("situations", 200)), len(holders))
        self.asked = []
        for u in rng.choice(holders, size=count, replace=False):
            u = int(u)
            self.asked.append({"X": world._inputs(u, [u] + list(f[1][u]), f[0], f[2], f[3], f[4], f[5]),
                               "tokens": int(world.tokens[u])})
        world.rng = world_rng
        self.reference = self.decisions(first)
        phase = world.blotto_phase

        def followed(*args: Any, **kwargs: Any) -> Any:
            self.follow()
            return phase(*args, **kwargs)

        world.blotto_phase = followed

    def follow(self) -> None:
        brains = self.world.brains
        for b in brains.values():
            if b.brain_id not in self.ids and b.parent_brain_id in self.ids:
                self.ids.add(b.brain_id)

    def decisions(self, brain: Any) -> np.ndarray:
        out = np.zeros((len(self.asked), 2), dtype=np.int64)
        for j, p in enumerate(self.asked):
            Y = brain.forward(p["X"])
            frac = Y[self.heads["REPRO_FRACTION"], :].mean(axis=1)
            va, vb = max(0.0, float(frac[0])), max(0.0, float(frac[1]))
            share = va / (va + vb) if va + vb > 0 else 0.5
            tokens = int(np.floor(share * p["tokens"]))
            out[j] = (tokens if tokens >= self.world.cfg.min_child else 0, int(np.argmax(Y[self.heads["BLOTTO"], :])))
        return out

    def read(self, mine: List[int]) -> Dict[str, Any]:
        held: Dict[int, int] = {}
        one: Dict[int, Any] = {}
        for u in mine:
            b = self.world.brains[u]
            held[b.brain_id] = held.get(b.brain_id, 0) + 1
            one.setdefault(b.brain_id, b)
        if not held:
            return {"genotypes": 0, "agreement": None}
        agree = {g: float((self.decisions(one[g]) == self.reference).all(axis=1).mean()) for g in held}
        total = sum(held.values())
        return {"genotypes": len(held), "line_genotypes": len(self.ids),
                "agreement": sum(agree[g] * held[g] for g in held) / total,
                "agreement_least": min(agree.values())}


def ecology(trial: Dict[str, Any], stop: Callable[[Any, int], bool]) -> Optional[Dict[str, Any]]:
    """
    Many strategies in one world: the world of one era, every agent (every island, under agent islands)
    dealt one of the trial's strategies in equal numbers (gol_strategies.deal), under the run's rules or
    with some of them changed for the trial. The series holds every strategy's agents and tokens, in the
    order of `strategies`, with the world's agents and links, every tenth iteration and at the last. It
    ends when one strategy or none is left, unless it says `play_on`.
    """
    cfg = SimConfig.from_dict({**store.source_config(trial["run"]), **trial.get("rules", {})})
    cfg.extinction_threshold = 0
    # Every brain is dealt a strategy, so the world's own are loaded blank, in the shape the trial's rules give.
    kept = gol_strategies.blank_brains(store.kept_world(trial["run"], int(trial["era"])), cfg)
    world = GraphOfLife.GraphOfLife.from_checkpoint(kept, cfg)
    world.rng = np.random.RandomState(int(trial["seed"]))
    names = gol_strategies.strategies_of(trial["strategies"])
    gol_strategies.deal(world, names, int(trial["seed"]))
    column = {gol_strategies.STRATEGY_IDS[name]: k for k, name in enumerate(names)}
    series: List[Dict[str, Any]] = []

    def count(t: int) -> Dict[str, Any]:
        agents, tokens = [0] * len(names), [0] * len(names)
        for u in world.G.nodes():
            k = column[world.brains[u].brain_id]
            agents[k] += 1
            tokens[k] += int(world.tokens[u])
        return {"t": t, "agents": agents, "tokens": tokens, "world": world.G.number_of_nodes(),
                "links": world.G.number_of_edges()}

    T = int(trial["T"])
    for t in range(T + 1):
        if t:
            dead = gol_tournament.died_out(world.step(record_decisions=False))
            if stop(world, t):
                return None
            if dead:
                series.append({"t": t, "agents": [0] * len(names), "tokens": [0] * len(names), "world": 0,
                               "links": 0})
                break
        now = count(t)
        over = sum(a > 0 for a in now["agents"]) <= 1 and not trial.get("play_on")
        if t % EVERY == 0 or t == T or over:
            series.append(now)
        if over:
            break
    return {"strategies": names, "series": series}


def sequel(trial: Dict[str, Any], stop: Callable[[Any, int], bool]) -> Optional[Dict[str, Any]]:
    """
    A kept world played on: nothing planted and nothing switched off. A line is a brain and every brain
    copied from it, changed or not; the trial names the line's brains at the era, and every brain made
    from one of them after that joins it. The series is an invasion's, with the line as `mine`.
    """
    cfg = SimConfig.from_dict({**store.source_config(trial["run"]), **trial.get("rules", {})})
    cfg.extinction_threshold = 0
    world = GraphOfLife.GraphOfLife.from_checkpoint(store.kept_world(trial["run"], int(trial["era"])), cfg)
    world.rng = np.random.RandomState(int(trial["seed"]))
    line = set(trial.get("line", []))
    absent = sorted(line - {b.brain_id for b in world.brains.values()})
    if absent:
        raise ValueError(f"the world {trial['run']} kept at {trial['era']} has no brain {absent[0]}"
                         + (f", nor {len(absent) - 1} more of the line" if len(absent) > 1 else ""))
    series: List[Dict[str, int]] = []
    for t in range(int(trial["T"]) + 1):
        if t:
            frames = world.step(record_decisions=False)
            # A brain is changed at a birth and when its agent takes a node, so in either phase; a
            # brain new in a phase was copied from one that was there before it, as its frame says.
            for frame in frames:
                line |= {b for b, of in zip(frame["brain_ids"], frame["parent_brain_ids"]) if of in line}
            if stop(world, t):
                return None
            if gol_tournament.died_out(frames):
                series.append({"t": t, "agents": 0, "links": 0, "mine": 0, "tokens": 0, "richest": 0})
                break
        ids = list(world.G.nodes())
        mine = [u for u in ids if world.brains[u].brain_id in line]
        series.append({"t": t, "agents": len(ids), "links": world.G.number_of_edges(), "mine": len(mine),
                       "tokens": int(sum(world.tokens[u] for u in mine)),
                       "richest": int(max(world.tokens[u] for u in ids)) if ids else 0})
        if not ids:
            break
    return {"series": series}


def assay(trial: Dict[str, Any], stop: Callable[[Any, int], bool]) -> Optional[Dict[str, Any]]:
    source = trial["run"]
    return gol_tournament.assay(store.source_config(source), store.kept_world(source, int(trial["era"])),
                                int(trial["T"]), int(trial["seed"]), trial["operator"], int(trial["mutants"]),
                                int(trial["controls"]), on_step=stop, world_seed=trial.get("world_seed"),
                                swap=trial.get("swap"))


PLAY = {"contest": contest, "invasion": invasion, "ecology": ecology, "sequel": sequel, "assay": assay}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--spec", help="how to make the trial, as JSON, if it does not exist")
    parser.add_argument("--fault-at", type=int, help="unused: a trial has no checkpoint to cut")
    args = parser.parse_args()

    # The engine has to be the copy this file sits in, as for the worker.
    for module in (GraphOfLife, gol_strategies, gol_tournament, store):
        if os.path.dirname(os.path.abspath(module.__file__)) != HERE:
            print(f"refusing: {module.__name__} comes from {module.__file__}, not {HERE}",
                  file=sys.stderr)
            return EXIT_REFUSED

    run_id = args.run_id
    if not os.path.exists(os.path.join(store.run_dir(run_id), "meta.json")):
        spec = json.loads(args.spec)
        gol_strategies.check_trial(spec["trial"])
        cfg = SimConfig.from_dict(spec["config"], stored=False)
        store.create_run(spec["name"], cfg, run_id=run_id, record=spec["record"], lab=spec["lab"],
                         trial=spec["trial"])
    meta = store.load_meta(run_id)
    trial = meta["trial"]
    try:
        gol_strategies.check_trial(trial)
    except ValueError as exc:
        store.update_meta(run_id, lab_blocked=str(exc))
        print(f"refusing {run_id}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    asked = {"stop": False}
    signal.signal(signal.SIGTERM, lambda *_: asked.update(stop=True))
    signal.signal(signal.SIGINT, lambda *_: asked.update(stop=True))
    parent = os.getppid()

    def stop(world, t: int) -> bool:
        if t % EVERY == 0:
            store.update_meta(run_id, iteration=t, status="running")
        return asked["stop"] or os.getppid() != parent

    started = time.time()
    with store.hold(run_id):
        store.update_meta(run_id, iteration=0, status="running", checkpoint_iteration=0)
        try:
            result = PLAY[trial["kind"]](trial, stop)
        except ValueError as exc:
            store.update_meta(run_id, lab_blocked=str(exc), status="idle")
            print(f"refusing {run_id}: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        if result is None:
            store.update_meta(run_id, iteration=0, status="idle")
            return 0
        engine = {}
        if os.path.exists(os.path.join(HERE, "ENGINE.json")):
            with open(os.path.join(HERE, "ENGINE.json")) as f:
                engine = json.load(f)
        store.write_json(os.path.join(store.run_dir(run_id), "result.json"),
                         {"trial": trial, "result": result, "engine": engine,
                          "seconds": round(time.time() - started, 1), "environment": environment()},
                         indent=1)
        store.update_meta(run_id, iteration=args.until, checkpoint_iteration=args.until, status="done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
