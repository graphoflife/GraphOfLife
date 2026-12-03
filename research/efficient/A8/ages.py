"""Card A8, checked on 3 December 2026: how old are the agents of round 3's living worlds, read from their frames?
Plays nothing.   python3 research/efficient/A8/ages.py

A8 took an agent's lifetime as 1 / (births per agent and iteration). That is right only if a child that is born
lives like any other agent. Where most children are gone again in the phase they are born in (as in the worlds of
Experiment 46 with stakes pooled by family, research/efficient/pools/pools.py), births say nothing of how long the
agents that stand live. Here the ages are read directly: at ten iterations from 2,000 to 2,900 of each world, the
median age of the agents after the game, the share of them older than ten iterations, the children born for each
agent in the reproduction phase, the share of those children who are still there when the phase ends, and the
share of the nodes that have another brain after the game than before it: an agent's age is its node's, and a node
that is taken in the game keeps its age and gets its taker's brain."""
import gzip, json, os, statistics, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, ROOT)
import gol_store

HERE = os.path.dirname(os.path.abspath(__file__))
AT = range(2000, 3000, 100)


def frame(folder, n):
    path = os.path.join(folder, f"frame_{n:05d}.json.gz")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    with gzip.open(path) as f:
        return json.load(f)


def read(run_id):
    folder = os.path.join(gol_store.run_dir(run_id), "frames")
    ages, old, births, alive, before, nodes, taken = [], [], 0, 0, 0, 0, 0
    for it in AT:
        repro, game = frame(folder, 2 * it), frame(folder, 2 * it + 1)
        if repro is None or game is None or not game["ages"]:
            continue
        ages.append(statistics.median(game["ages"]))
        old.append(sum(a > 10 for a in game["ages"]) / len(game["ages"]))
        mine = set(repro["ids"])
        born = repro["decisions"]["births"]
        births += len(born); alive += sum(b["child"] in mine for b in born); before += repro["nodes_before"]
        brain, after = dict(zip(repro["ids"], repro["brain_ids"])), dict(zip(game["ids"], game["brain_ids"]))
        nodes += len(brain); taken += sum(u in after and after[u] != b for u, b in brain.items())
    if not ages:
        return None
    return {"median_age": statistics.median(ages), "older_than_10": statistics.mean(old),
            "births": births / before, "children_alive": alive / births if births else None,
            "taken": taken / nodes, "frames": len(ages)}


if __name__ == "__main__":
    a8 = {r["id"]: r for r in json.load(open(os.path.join(HERE, "a8.json")))}
    rows = []
    for run_id, r in a8.items():
        try:
            got = read(run_id)
        except (OSError, KeyError, ValueError) as exc:
            got = None
            print(f"{r['world']}: not read ({type(exc).__name__})", flush=True)
        if got is None:
            continue
        rows.append({"world": r["world"], "id": run_id, "lifetime_by_births": r["lifetime"], **got})
        alive = "none born" if got["children_alive"] is None else f"{got['children_alive']:.0%} of children still there"
        print(f"{r['world']:<18} by births {r['lifetime']:5.1f}   median age {got['median_age']:7.1f}   older than 10: "
              f"{got['older_than_10']:.0%}   births per agent {got['births']:.2f}, {alive}; "
              f"nodes with another brain after a game {got['taken']:.0%}", flush=True)
    ages = [r["median_age"] for r in rows]
    print(f"\n{len(rows)} worlds read. Median age of the agents: median over worlds {statistics.median(ages):.1f}, least {min(ages):.1f}, "
          f"most {max(ages):.1f}; {sum(a >= 5 for a in ages)} worlds of 5 or more, {sum(a >= 10 for a in ages)} of 10 or more, "
          f"{sum(a >= 100 for a in ages)} of 100 or more.")
    print(f"By births (A8): median {statistics.median(r['lifetime_by_births'] for r in rows):.1f}; "
          f"{sum(r['lifetime_by_births'] >= 10 for r in rows)} worlds of 10 or more.")
    stillborn = [r for r in rows if r["children_alive"] is not None and r["children_alive"] < 0.5]
    print(f"Worlds in which fewer than half the children are still there when their phase ends: {len(stillborn)}.")
    taken = [r["taken"] for r in rows]
    print(f"Nodes with another brain after a game: median over worlds {statistics.median(taken):.0%}, least {min(taken):.0%}, "
          f"most {max(taken):.0%}; {sum(t < 0.1 for t in taken)} worlds under 10%.")
    old = [r for r in rows if r["median_age"] >= 10]
    print(f"In the {len(old)} worlds with a median age of 10 or more: {min(r['taken'] for r in old):.0%} to {max(r['taken'] for r in old):.0%}.")
    calm = sorted((r for r in rows if r["taken"] < 0.2), key=lambda r: r["taken"])
    print("Worlds under 20%: " + ", ".join(f"{r['world']} {r['taken']:.0%} (median age {r['median_age']:.1f})" for r in calm))
    json.dump(rows, open(os.path.join(HERE, "ages.json"), "w"), indent=1)
