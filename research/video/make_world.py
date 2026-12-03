"""Cut a ball of agents out of a world the lab kept, for the video's pictures: the agents within a few links of one
agent, their links among themselves and their tokens. Reads a kept world; plays nothing.

    GOL_RUNS_DIR=<runs> python3 research/video/make_world.py B1-30000-d6955f-s3026 3000 300

Writes research/video/data/<run>-<iteration>.json, which the scenes read, so that rendering needs no run folder."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import gol_store

HERE = os.path.dirname(os.path.abspath(__file__))


def ball(run_id, iteration, want, seed=1):
    world = gol_store.kept_world(run_id, iteration)
    edges = np.asarray(world["edges"]).reshape(-1, 2)
    tokens = np.asarray(world["tokens"])
    n = len(tokens)
    near = [[] for _ in range(n)]
    for a, b in edges:
        near[a].append(int(b)); near[b].append(int(a))
    rng = np.random.default_rng(seed)
    # start from an agent with a usual number of links, and take whole rings of neighbours until there are enough
    middle = int(np.median([len(x) for x in near]))
    start = int(rng.choice([i for i in range(n) if len(near[i]) == middle]))
    inside, ring = {start}, [start]
    while len(inside) < want and ring:
        nxt = []
        for u in ring:
            for v in near[u]:
                if v not in inside and len(inside) < want:
                    inside.add(v); nxt.append(v)
        ring = nxt
    order = sorted(inside)
    at = {u: i for i, u in enumerate(order)}
    kept = [[at[int(a)], at[int(b)]] for a, b in edges if int(a) in at and int(b) in at]
    return {"run": run_id, "iteration": iteration, "agents_in_world": n, "links_in_world": int(len(edges)),
            "start": at[start], "tokens": [int(tokens[u]) for u in order], "edges": kept}


if __name__ == "__main__":
    run_id, iteration, want = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = ball(run_id, iteration, want)
    path = os.path.join(HERE, "data", f"{run_id}-{iteration}.json")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(f"{path}: {len(out['tokens'])} agents of {out['agents_in_world']}, {len(out['edges'])} links among them")
