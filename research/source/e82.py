"""Experiment 82: does a world fed at one node gather around it and hold together?

Read from every frame of every world of the experiment (book/experiments/E82.json), from iteration 500 to the end.
For a world fed at one node, the distance of every agent from the source is counted in links (breadth first, on
the network the frame holds; an agent in another piece has no distance). Then, by distance:

    tokens      every agent's tokens in every game frame (after the game and its cleanup)
    births      births in a reproduction, by the parent's distance in the game frame before it (the world the
                parents were in), over the agents at that distance there
    taken       nodes taken in a game (winner not the owner), by the node's distance in the reproduction frame
                before it (the world the game was played in), over the nodes at that distance there

and for every world: the share of agents in the largest piece of the network after each game; and from its
statistics, medians over the same iterations of the agents, links an agent, tokens, tokens an agent, births an
agent in a reproduction and agents starved in a game, with the inflow an iteration where tokens are fed.

The thesis's tests, in every world fed at one node (bands: within two steps, eight steps or more):
    (1) the median of all tokens held within two steps over that of eight or more, at least 3
    (2) births per agent within two steps over those at eight or more, at least 2
    (3) the share taken within two steps above that at every greater distance (each distance from 3 on, and 8+)
    (4) the largest piece at least 0.9 of the agents in every game
and its refutation: the ratio of (1) below 1.5; the largest piece below 0.9 in a tenth of the games or more; or
the world dead (agents at 20 or fewer, or the source lost).

Plays nothing. Writes research/source/e82.json.

    python3 research/source/e82.py
"""
import gzip
import json
import os
import sys
from collections import defaultdict, deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
import gol_plan                                                          # noqa: E402
import gol_store as store                                                # noqa: E402

FROM = 500
NEAR, FAR = 2, 8
DEAD_AT = 20


def frame(run_id, n):
    with gzip.open(os.path.join(store.run_dir(run_id), "frames", f"frame_{n:05d}.json.gz"), "rt") as f:
        return json.load(f)


def network(fr):
    near = defaultdict(list)
    for u, v in fr["edges"]:
        near[u].append(v)
        near[v].append(u)
    return near


def distances(fr, near):
    """Links from the source to every agent of its piece."""
    src = fr.get("source")
    if src is None:
        return {}
    dist = {src: 0}
    todo = deque([src])
    while todo:
        u = todo.popleft()
        for v in near[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                todo.append(v)
    return dist


def largest_share(ids, near):
    seen, best = set(), 0
    for s in ids:
        if s in seen:
            continue
        seen.add(s)
        size, todo = 0, [s]
        while todo:
            u = todo.pop()
            size += 1
            for v in near[u]:
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
        best = max(best, size)
    return best / len(ids) if ids else 0.0


def band(d):
    return "near" if d <= NEAR else ("far" if d >= FAR else str(d))


def books(run_id):
    """Medians from the statistics, iterations FROM on."""
    with open(os.path.join(store.run_dir(run_id), "stats.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    games = [r for r in rows if r["phase"] == 2 and r["iteration"] >= FROM]
    repro = [r for r in rows if r["phase"] == 1 and r["iteration"] >= FROM]
    if not games:
        return {}
    med = lambda xs: float(np.median(xs)) if xs else None                # noqa: E731
    cfg = store.load_meta(run_id)["config"]
    return {"agents": med([r["nodes"] for r in games]),
            "links_an_agent": med([r["edges"] / r["nodes"] for r in games if r["nodes"]]),
            "tokens": med([r["tokens"] for r in games]),
            "tokens_an_agent": med([r["tokens"] / r["nodes"] for r in games if r["nodes"]]),
            "births_an_agent": med([(r.get("births") or 0) / r["nodes_before"] for r in repro if r["nodes_before"]]),
            "starved_in_a_game": med([r.get("starved") or 0 for r in games]),
            "inflow_an_iteration": 2 * int(cfg.get("tokens_created_per_phase") or 0)}


def read(run_id):
    meta = store.load_meta(run_id)
    files = int(meta.get("frame_count") or 0)
    fed_at_node = store.load_meta(run_id)["config"].get("source") == "node"
    tokens = defaultdict(list)
    births, parents = defaultdict(int), defaultdict(int)
    taken, held = defaultdict(int), defaultdict(int)
    largest, agents, lost = [], [], False
    before = None                                                       # the frame before, and its distances
    for n in range(2 * FROM, files):
        fr = frame(run_id, n)
        near = network(fr)
        ids = fr["ids"]
        dist = distances(fr, near) if fed_at_node else {}
        if fed_at_node and fr.get("source") is None:
            lost = True
        if fr["phase"] == 2:                                             # the game and its cleanup
            largest.append(largest_share(ids, near))
            agents.append(len(ids))
            for a, t in zip(ids, fr["tokens"]):
                if a in dist:
                    tokens[band(dist[a])].append(t)
            if before is not None and before[1]:
                bd = before[1]
                for d in bd.values():
                    held[band(d)] += 1
                for w in fr["decisions"]["winners"]:
                    if w["node"] != w["winner"] and w["node"] in bd:
                        taken[band(bd[w["node"]])] += 1
        elif before is not None and before[1]:                           # reproduction, after a game frame
            bd = before[1]
            for d in bd.values():
                parents[band(d)] += 1
            for b in fr["decisions"]["births"]:
                if b["agent"] in bd:
                    births[band(bd[b["agent"]])] += 1
        before = (fr, dist)
    order = ["near"] + [str(d) for d in range(NEAR + 1, FAR)] + ["far"]
    out = {"run": run_id, "status": meta.get("status"), "iterations": int(meta.get("iteration") or 0),
           "fed_at_node": fed_at_node, "games_read": len(largest),
           "largest_median": float(np.median(largest)) if largest else None,
           "largest_least": float(min(largest)) if largest else None,
           "games_below_0_9": float(np.mean(np.array(largest) < 0.9)) if largest else None,
           "agents_median": float(np.median(agents)) if agents else None,
           "agents_least": int(min(agents)) if agents else None, "source_lost": lost, "books": books(run_id)}
    if fed_at_node and largest:
        out["by_distance"] = {
            b: {"tokens_median": float(np.median(tokens[b])) if tokens[b] else None,
                "agent_games": len(tokens[b]),
                "births_per_agent": births[b] / parents[b] if parents[b] else None,
                "taken_share": taken[b] / held[b] if held[b] else None}
            for b in order}
        bd = out["by_distance"]
        t_near, t_far = bd["near"]["tokens_median"], bd["far"]["tokens_median"]
        b_near, b_far = bd["near"]["births_per_agent"], bd["far"]["births_per_agent"]
        farther = [bd[b]["taken_share"] for b in order[1:] if bd[b]["taken_share"] is not None]
        out["tests"] = {
            "tokens_ratio": t_near / t_far if t_near is not None and t_far else None,
            "births_ratio": b_near / b_far if b_near is not None and b_far else None,
            "taken_highest_near": (bd["near"]["taken_share"] is not None and bool(farther)
                                   and bd["near"]["taken_share"] > max(farther)),
            "one_piece": out["games_below_0_9"] == 0}
    return out


def verdict(fed):
    """The thesis's line over the worlds fed at one node."""
    def dead(w):
        return (w["status"] == "extinct" or w["source_lost"] or not w["games_read"]
                or (w["agents_least"] or 0) <= DEAD_AT)

    def holds(w):
        t = w.get("tests") or {}
        return (not dead(w) and (t.get("tokens_ratio") or 0) >= 3 and (t.get("births_ratio") or 0) >= 2
                and t.get("taken_highest_near") and t.get("one_piece"))

    def fails(w):
        t = w.get("tests") or {}
        return (dead(w) or (t.get("tokens_ratio") is not None and t["tokens_ratio"] < 1.5)
                or (w["games_below_0_9"] or 0) >= 0.1)

    held, failed = sum(map(holds, fed)), sum(map(fails, fed))
    return {"held_in": held, "failed_in": failed,
            "verdict": "confirmed" if held >= 2 else ("refuted" if failed >= 2 else "undecided")}


def main():
    out = {"from": FROM, "worlds": {}}
    for spec in gol_plan.experiment_runs("E82"):
        got = read(spec.run_id)
        out["worlds"][spec.condition] = got
        t = got.get("tests", {})
        print(f"{spec.condition:28s} {got['status']:8s} {got['iterations']:5d}  largest {got['largest_median']}  "
              f"below 0.9 {got['games_below_0_9']}  agents {got['agents_median']}  {t}", flush=True)
    out["thesis"] = verdict([w for w in out["worlds"].values() if w["fed_at_node"]])
    print(out["thesis"])
    with open(os.path.join(HERE, "e82.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
