"""
How much of the engine a combination of settings uses: the author's rule of thumb (11 December 2026), "the less
lines of code a certain combination theoretically would need to code that specific algorithm, the simpler it is".

A world of the combination is made and played for ITERATIONS iterations in memory (nothing recorded), and every
line of the repository's own code that runs is counted, from making the world on: GraphOfLife.py and the modules
it calls (gol_rounds.py for the games placed a token at a time, and the like), not numpy or networkx. The count is the size of the algorithm
that combination is, as the engine writes it: code a combination never reaches would not be needed to write it.
It is a rule of thumb, not an exact measure: a line is a line however much it does, and a few lines run only
when an event happens (a death, a full network) that a short world may not reach.

The combinations come from sampler 4 (gol_screen.SPACE_4), the settings the notebook draws worlds from:

    minimal     every setting at its value that runs the fewest lines, chosen greedily from B1, with the
                world kept valid; the smallest world the engine can play under sampler 4
    ladder      from the minimal combination, each setting moved alone to each of its other values: the lines it
                adds. The steps that add least are the low-hanging fruit, the next simplest worlds

    game        the minimal combination with the game, and from it each setting moved alone: the ladder among
                the worlds with a game, which start 156 lines higher

    python3 research/simple/lines.py [--iterations 3] [--tokens 10000]
        writes research/simple/lines.json
    python3 research/simple/lines.py --game
        reads it, writes research/simple/lines_game.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import GraphOfLife as engine  # noqa: E402
import gol_plan  # noqa: E402
import gol_screen  # noqa: E402
from gol_config import SimConfig  # noqa: E402

ENGINE = os.path.abspath(engine.__file__)
#: The repository's own code: any file in its top folder (the engine and the modules it calls).
OWN = os.path.dirname(ENGINE) + os.sep
ITERATIONS = 3
TOKENS = 10000
VERSION = 4


def own(filename: str) -> bool:
    """A Python file of the repository's top folder (not "<frozen ...>" or code compiled at run time)."""
    return filename.endswith(".py") and os.path.isabs(filename) and os.path.dirname(filename) + os.sep == OWN


def lines_run(config: Dict[str, Any], iterations: int = ITERATIONS) -> Set[Tuple[str, int]]:
    """Every line of the repository's own code that runs while a world of this configuration is made and played."""
    seen: Set[Tuple[str, int]] = set()
    mine: Dict[str, bool] = {}

    def local(frame, event, arg):
        if event == "line":
            seen.add((frame.f_code.co_filename, frame.f_lineno))
        return local

    def tracer(frame, event, arg):
        name = frame.f_code.co_filename
        if name not in mine:
            mine[name] = own(name)
        if mine[name]:
            seen.add((name, frame.f_lineno))
            return local
        return None

    cfg = SimConfig.from_dict(config)
    sys.settrace(tracer)
    try:
        world = engine.new_world(cfg)
        for _ in range(iterations):
            if not world.brains:
                break
            world.step(record_decisions=False)
    finally:
        sys.settrace(None)
    return seen


def with_rules(drawn: Dict[str, Any], tokens: int) -> Dict[str, Any]:
    """A drawn combination as a whole configuration: B1 under it, sampler 4's rules and islands applied."""
    config = {**gol_plan.baseline("B1"), **drawn, "total_tokens": tokens}
    for setting, value, needs in gol_screen.RULES[VERSION]:
        if gol_screen._applies(needs, {**config, **drawn}):
            config[setting] = value
    gol_screen._table_of_islands(config)
    return config


def b1() -> Dict[str, Any]:
    """B1's value of every drawn setting, the islands' switches left out."""
    return {k: v for k, v in gol_screen.full({}, VERSION).items() if not k.startswith("islands.")}


def valid(drawn: Dict[str, Any]) -> bool:
    """
    Whether every setting whose needs fail is at a value it may hold then: B1's, or the sampler's first value,
    which sampler 4 gives it (gol_screen.draw); both leave it unread. Any other value needs its needs met.
    """
    base = b1()
    for setting in gol_screen.space(VERSION):
        name, needs = setting[0], setting[3]
        if name in drawn and drawn[name] not in (base.get(name), gol_screen.default_of(setting)) \
                and not gol_screen._applies(needs, drawn):
            return False
    return True


def count(drawn: Dict[str, Any], tokens: int, iterations: int) -> Optional[int]:
    try:
        SimConfig.from_dict(with_rules(drawn, tokens)).validate() if hasattr(SimConfig, "validate") else None
        return len(lines_run(with_rules(drawn, tokens), iterations))
    except Exception as e:  # a combination the engine refuses: not a world
        return None


def minimal(tokens: int, iterations: int) -> Tuple[Dict[str, Any], int, List[Dict[str, Any]]]:
    """Greedy: move one setting at a time to the value that runs fewest lines, until no move runs fewer."""
    space = [s for s in gol_screen.space(VERSION) if not s[0].startswith("islands.")]
    drawn = b1()
    best = count(drawn, tokens, iterations)
    steps = [{"set": None, "lines": best}]
    improved = True
    while improved:
        improved = False
        for name, kind, values, needs in space:
            for value in gol_screen.values_of((name, kind, values, needs)):
                if value == drawn[name]:
                    continue
                trial = {**drawn, name: value}
                if not valid(trial):
                    continue
                n = count(trial, tokens, iterations)
                if n is not None and n < best:
                    drawn, best, improved = trial, n, True
                    steps.append({"set": [name, value], "lines": n})
                    print(f"  {name} = {value!r}: {n} lines", flush=True)
    return drawn, best, steps


def ladder(base: Dict[str, Any], lines: int, tokens: int, iterations: int) -> List[Dict[str, Any]]:
    space = [s for s in gol_screen.space(VERSION) if not s[0].startswith("islands.")]
    out = []
    for name, kind, values, needs in space:
        for value in gol_screen.values_of((name, kind, values, needs)):
            if value == base[name]:
                continue
            trial = {**base, name: value}
            if not valid(trial):
                continue
            n = count(trial, tokens, iterations)
            if n is not None:
                out.append({"set": [name, value], "lines": n, "adds": n - lines})
    return sorted(out, key=lambda r: r["adds"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iterations", type=int, default=ITERATIONS)
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--game", action="store_true", help="the ladder from the minimal world with the game")
    a = ap.parse_args()
    if a.game:
        base = {**json.load(open(os.path.join(HERE, "lines.json")))["minimal"], "game": True}
        n = count(base, a.tokens, a.iterations)
        print(f"minimal with the game: {n} lines", flush=True)
        rungs = ladder(base, n, a.tokens, a.iterations)
        for r in rungs:
            if r["adds"]:
                print(f"  {r['set'][0]} = {r['set'][1]!r}: {r['adds']:+d}", flush=True)
        with open(os.path.join(HERE, "lines_game.json"), "w") as f:
            json.dump({"iterations": a.iterations, "tokens": a.tokens, "base": base, "lines": n,
                       "ladder": rungs}, f, indent=1)
        return
    total = sum(1 for _ in open(ENGINE))          # the engine file alone, for scale
    b1_lines = count(b1(), a.tokens, a.iterations)
    print(f"B1: {b1_lines} of the engine's {total} lines", flush=True)
    drawn, lines, steps = minimal(a.tokens, a.iterations)
    print(f"minimal: {lines} lines", flush=True)
    rungs = ladder(drawn, lines, a.tokens, a.iterations)
    for r in rungs[:25]:
        print(f"  + {r['set'][0]} = {r['set'][1]!r}: +{r['adds']}", flush=True)
    with open(os.path.join(HERE, "lines.json"), "w") as f:
        json.dump({"iterations": a.iterations, "tokens": a.tokens, "engine_lines": total, "b1": b1_lines,
                   "minimal": drawn, "minimal_lines": lines, "steps": steps, "ladder": rungs}, f, indent=1)


if __name__ == "__main__":
    main()
