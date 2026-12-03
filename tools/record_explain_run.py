#!/usr/bin/env python3
"""
record_explain_run.py -- record the small world the Explanation walks through.

The Explanation shows one real run, stepped through a stage at a time: the
observation, the births, the cull, the staking, the conquest, the pruning, the
mutation. A recorded frame is far too coarse for that — it is written once a
phase, so all of those land in the same frame and cannot be told apart. The
engine offers a snapshot at each stage instead, through the `on_step` hook it
leaves switched off; this turns it on and writes down what comes back.

    python3 tools/record_explain_run.py

The window was not picked by hand. Its first iteration is the one a reader
sees first, so that is the one searched for: every mechanic has to show in it
plainly, and above all the two cleanups, which in most iterations remove only
an agent or two. A search over 40 seeds and every starting point settled, on
2026-12-03, on seed 7 from iteration 35, in a world of 1,000 tokens that starts
with 80 agents. In that iteration 110 agents have 32 children, hand 71 links
over, lose 10 agents to starvation and 2 to the largest-piece rule after
reproduction, take 74 nodes in the game (41 of them by revolt), cut 21 unused
links, and lose 7 more agents to starvation and 19 to the largest-piece rule.
The ten iterations kept hold between 80 and 142 agents. The world before was
half as large (seed 1 from iteration 96, 500 tokens), and its first cleanup
removed two agents, which is too few to see.

Nothing here belongs to the Explanation in particular. What comes out is a list
of stages, each a graph plus a bag of marks naming who did what, which is the
same shape the Viewer could produce from a live run's own decision records.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GraphOfLife import new_world           # noqa: E402
from gol_config import SimConfig                  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "web", "data", "explain-run.json")

# Chosen by tools/record_explain_run.py --search; see the note above.
SEED = 7
SKIP = 34             # iterations computed and thrown away
KEEP = 10
TOKENS = 1000
AGENTS = 80


def config(seed: int) -> SimConfig:
    return SimConfig(total_tokens=TOKENS, n_nodes=AGENTS, k_neighbors=4,
                     hidden_layers=[24, 16], message_amount=3,
                     random_input_amount=2, seed=seed)


def record(seed: int, skip: int, keep: int, out: str) -> None:
    world = new_world(config(seed))
    for _ in range(skip):
        world.step()

    stages: list = []
    world.on_step = stages.append
    for _ in range(keep):
        world.step()
    world.on_step = None

    # Positions are worked out in the browser by the same force layout the rest
    # of the site uses, so nothing about the geometry is decided here.
    payload = {
        "seed": seed,
        "from_iteration": skip + 1,
        "iterations": keep,
        "tokens": TOKENS,
        "stages": stages,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(payload, handle, separators=(",", ":"))

    order = []
    for stage in stages:
        if stage["step"] not in order:
            order.append(stage["step"])
    sizes = [len(s["ids"]) for s in stages]
    print(f"wrote {out}")
    print(f"  {len(stages)} stages over {keep} iterations, "
          f"{len(order)} distinct: {', '.join(order)}")
    print(f"  {min(sizes)}-{max(sizes)} agents, {os.path.getsize(out) / 1e3:.0f} KB")


def search(first: int, last: int) -> None:
    """Look for a window whose first iteration shows every mechanic plainly, in a world that stays followable."""
    found = []
    for seed in range(first, last + 1):
        world = new_world(config(seed))
        rows = []
        for i in range(140):
            repro, game = world.step(record_decisions=True)
            d1 = repro.get("decisions") or {}
            d2 = game.get("decisions") or {}
            winners = d2.get("winners") or []
            births = d1.get("births") or []
            rows.append({
                "it": i + 1, "before": repro["nodes_before"], "most": repro["nodes_before"] + len(births),
                "agents": game["summary"]["nodes"], "births": len(births),
                "handovers": sum(len(b.get("handed_over") or []) for b in births),
                "repro_starved": repro["cleanup"]["starved"], "repro_stranded": repro["cleanup"]["orphaned"],
                "game_starved": game["cleanup"]["starved"], "game_stranded": game["cleanup"]["orphaned"],
                "revolutions": sum(1 for x in winners if x.get("revolt", 0) > 0),
                "conquests": sum(1 for x in winners if x["winner"] != x["node"]),
                "pruned": len(d2.get("pruned_edges") or []),
            })
            if game["summary"]["nodes"] < 8:
                break

        for start in range(20, len(rows) - KEEP):
            window = rows[start:start + KEEP]
            f = window[0]
            sizes = [r["agents"] for r in window] + [r["most"] for r in window]
            if not 85 <= f["before"] <= 135 or max(sizes) > 230 or min(r["agents"] for r in window) < 35:
                continue
            after_repro = f["repro_starved"] + f["repro_stranded"]
            after_game = f["game_starved"] + f["game_stranded"]
            # A cleanup that takes a third of the world is a collapse, not an example.
            if after_repro > 0.3 * f["most"] or after_game > 0.35 * f["most"]:
                continue
            # How plainly the first iteration shows each mechanic, by the one it shows least.
            score = min(f["births"] / 15, f["handovers"] / 8, after_repro / 12, after_game / 15, f["conquests"] / 25,
                        f["revolutions"] / 6, f["pruned"] / 10, (f["repro_stranded"] + f["game_stranded"]) / 4)
            found.append((score, seed, f, min(sizes), max(sizes)))
    found.sort(key=lambda entry: -entry[0])
    for score, seed, f, low, high in found[:25]:
        print(f"  {score:.2f}  seed {seed:2d} from {f['it']:3d}: {f['before']} agents, {f['births']} births, "
              f"{f['handovers']} handed over, after reproduction {f['repro_starved']} starved and "
              f"{f['repro_stranded']} stranded, {f['conquests']} nodes taken ({f['revolutions']} by revolt), "
              f"{f['pruned']} links cut, after the game {f['game_starved']} starved and {f['game_stranded']} "
              f"stranded; {low}-{high} agents over the window", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip", type=int, default=SKIP)
    parser.add_argument("--keep", type=int, default=KEEP)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--search", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="look for windows over a range of seeds instead")
    args = parser.parse_args()

    if args.search:
        search(*args.search)
    else:
        record(args.seed, args.skip, args.keep, args.out)


if __name__ == "__main__":
    main()
