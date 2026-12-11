"""
Does the game freeze under locks? A test world (tests/worlds.py, 3,000 tokens,
seed 7) played for 300 iterations, read every 50: how many kinds of lock and
key live, what share of the links are open in each direction, and how many
nodes changed hands in the last game. Quoted on book/pages/locks-and-keys.md.

    python3 research/locks/smoke.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

from worlds import new_world, small  # noqa: E402


def main() -> None:
    world = new_world(small(seed=7, locks=True))
    rows = []
    for it in range(1, 301):
        frames = world.step(record_decisions=True)
        if it % 50:
            continue
        nodes = list(world.G.nodes())
        tags = [world.lock_and_key(u) for u in nodes]
        edges = list(world.G.edges())
        open_ = sum(world._opens(a, b) + world._opens(b, a) for a, b in edges)
        rows.append({"iteration": it, "agents": len(nodes),
                     "locks": len({l for l, _ in tags}), "keys": len({k for _, k in tags}),
                     "open": round(open_ / max(1, 2 * len(edges)), 2),
                     "taken": sum(w["winner"] != w["node"] for w in frames[-1]["decisions"]["winners"]),
                     "longest": max(max(len(l), len(k)) for l, k in tags)})
        print(rows[-1])
    with open(os.path.join(HERE, "smoke.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
