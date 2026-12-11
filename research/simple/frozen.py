"""
Where do tokens pass only from parent to newborn? A check of the first rung of the simplest worlds
(book/pages/can-open-ended-evolution-happen-here.md, "Where tokens pass only to newborns, no line can gain").

Every agent belongs to the line of its founder (a newborn to its parent's). If the only way a token changes hands
is a birth, each line holds, forever, exactly what its founder held at the start: the theorem of the rung. Here a
world of each combination is played for ITERATIONS iterations with TOKENS tokens, and after every iteration the
tokens of every line are compared with what the line began with. A combination keeps the invariant or breaks it; the
first iteration at which it broke is reported.

With --lottery the same is asked of the next rung's worlds, with the game under the lottery: there the game moves
tokens between lines by design, and what is asked is whether anything else does, so each reproduction phase is
judged against the world just before it.

The combinations: the minimal one of research/simple/lines.json (every setting at its value that runs fewest lines
of the engine), and that one with each setting moved alone to each of its other values.

    python3 research/simple/frozen.py [--iterations 40]
        writes research/simple/frozen.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lines as L  # noqa: E402  (sets the paths and threads)

import GraphOfLife as engine  # noqa: E402
import gol_screen  # noqa: E402
from gol_config import SimConfig  # noqa: E402

ITERATIONS = 40


def line_tokens(world, founder: Dict[int, int]) -> Dict[int, int]:
    held: Dict[int, int] = {}
    for u in world.G.nodes():
        held[founder[u]] = held.get(founder[u], 0) + int(world.tokens.get(u, 0))
    return {k: v for k, v in held.items() if v}


def broken_at(config: Dict[str, Any], iterations: int = ITERATIONS, game_free: bool = False) -> Optional[int]:
    """
    The first iteration after whose reproduction phase, or (without game_free) whose game, some line holds other
    than it began with, or None if none did. With game_free, the game may move tokens between lines (the next
    rung, under the lottery, allows it): only the phases of reproduction are judged, each against the world as
    it was just before it.
    """
    world = engine.new_world(SimConfig.from_dict(config))
    founder = {u: u for u in world.G.nodes()}
    start = line_tokens(world, founder)
    original_spawn, original_reproduction = world._spawn_child, world.reproduction_phase
    broken = []

    def spawn(parent, *args, **kwargs):
        child, links = original_spawn(parent, *args, **kwargs)
        founder[child] = founder[parent]
        return child, links

    def reproduction(*args, **kwargs):
        before = line_tokens(world, founder)
        out = original_reproduction(*args, **kwargs)
        # A line that held tokens keeps an agent while the invariant holds, so the two must be equal.
        if line_tokens(world, founder) != before:
            broken.append(True)
        return out

    world._spawn_child, world.reproduction_phase = spawn, reproduction
    for it in range(1, iterations + 1):
        if not world.brains:
            break
        world.step(record_decisions=False)
        for u in world.G.nodes():                   # an agent made otherwise (a resurrection) starts a line
            founder.setdefault(u, u)
        if broken or (not game_free and line_tokens(world, founder) != start):
            return it
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iterations", type=int, default=ITERATIONS)
    ap.add_argument("--lottery", action="store_true",
                    help="from the minimal world with the game under the lottery: do tokens cross lines outside it?")
    a = ap.parse_args()
    base = json.load(open(os.path.join(HERE, "lines.json")))["minimal"]
    if a.lottery:
        # Coalitions belong to the largest stake. A node won keeps its id here, so the founder labels do not
        # follow a conquest; that does not matter, as only phases of reproduction are judged, against any
        # partition of the agents that newborns inherit.
        base = {**base, "game": True, "contest": "lottery", "allow_revolutions": False}
    rows = [{"set": None, "broken_at": broken_at(L.with_rules(base, L.TOKENS), a.iterations, a.lottery)}]
    print(f"minimal: broken at {rows[0]['broken_at']}", flush=True)
    for name, kind, values, needs in gol_screen.space(L.VERSION):
        if name.startswith("islands."):
            continue
        for value in gol_screen.values_of((name, kind, values, needs)):
            if value == base[name]:
                continue
            trial = {**base, name: value}
            if not L.valid(trial):
                continue
            try:
                at = broken_at(L.with_rules(trial, L.TOKENS), a.iterations, a.lottery)
            except Exception as e:  # a combination the engine refuses
                print(f"  {name} = {value!r}: refused ({type(e).__name__})", flush=True)
                continue
            rows.append({"set": [name, value], "broken_at": at})
            print(f"  {name} = {value!r}: {'keeps it' if at is None else f'broken in iteration {at}'}", flush=True)
    with open(os.path.join(HERE, "frozen_lottery.json" if a.lottery else "frozen.json"), "w") as f:
        json.dump({"iterations": a.iterations, "tokens": L.TOKENS, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
