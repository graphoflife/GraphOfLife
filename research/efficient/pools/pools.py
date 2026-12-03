"""What the worlds of Experiment 46 with stakes pooled by family are. Reads the runs' frames and kept numbers;
plays nothing.   python3 research/efficient/pools/pools.py

Under `pool = family` the stakes on a node count as one offer a family, and the node's own agent keeps it when its
family's offer is the largest. The reading, in windows of 20 iterations at several moments of each run:

  families    how many families the agents belong to, and the share of the agents in the largest
  other brain the share of the nodes that have another brain after the game than before it (the node was taken)
  lost        the share of the nodes that are gone after the game
  starved     the agents that starve in the reproduction phase, for every agent there before it
  births      the children born in the reproduction phase, for every agent there before it
  alive       the share of those children who are alive when the phase ends
  age         the median age of the agents after the game, in iterations
  Gini        of the agents' tokens after the game

Beside the three runs with pools, the runs of the experiment without them (the control, and four times the tokens)
while they lived.

Then, from the worlds each run kept: of the agents of a later moment, the share whose brain was already in the world
at an earlier one, and the share who are the same agent as then."""
import gzip, json, os, statistics, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import gol_plan, gol_store

HERE = os.path.dirname(os.path.abspath(__file__))
MOMENTS = (100, 300, 500, 1000, 2000, 5000, 10000, 13000, 15000, 19900)
SPAN = 20
ARMS = ("stakes pooled by family", "4 times the tokens", "control")


def frame(folder, n):
    path = os.path.join(folder, f"frame_{n:05d}.json.gz")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    with gzip.open(path) as f:
        return json.load(f)


def gini(tokens):
    x = np.sort(np.asarray(tokens, dtype=float))
    return float((2 * np.arange(1, len(x) + 1) - len(x) - 1).dot(x) / (len(x) * x.sum())) if x.sum() else 0.0


def window(folder, start):
    """The reading over SPAN iterations from `start`; None if a frame is missing or the world has ended."""
    nodes = taken = lost = before = starved = births = alive = 0
    families, largest, ages, ginis, agents = [], [], [], [], []
    for it in range(start, start + SPAN):
        repro, game = frame(folder, 2 * it), frame(folder, 2 * it + 1)
        if repro is None or game is None or repro["cleanup"].get("resurrected") or game["cleanup"].get("resurrected"):
            return None
        mine = dict(zip(repro["ids"], repro["brain_ids"]))
        after = dict(zip(game["ids"], game["brain_ids"]))
        nodes += len(mine)
        lost += sum(u not in after for u in mine)
        taken += sum(u in after and after[u] != b for u, b in mine.items())
        before += repro["nodes_before"]
        starved += repro["cleanup"]["starved"]
        births += len(repro["decisions"]["births"])
        alive += sum(b["child"] in mine for b in repro["decisions"]["births"])
        if game.get("family_ids"):
            count = np.unique(game["family_ids"], return_counts=True)[1]
            families.append(len(count))
            largest.append(count.max() / count.sum())
        ages.append(statistics.median(game["ages"]))
        ginis.append(gini(game["tokens"]))
        agents.append(len(after))
    out = {"agents": statistics.mean(agents), "other_brain": taken / nodes, "lost": lost / nodes,
           "starved": starved / before, "births": births / before, "alive": alive / births if births else None, "age": statistics.median(ages), "gini": statistics.mean(ginis)}
    if families:
        out.update(families=statistics.mean(families), largest=statistics.mean(largest))
    return out


def one_family_from(folder, last, step=100):
    """The first iteration, in steps of `step`, from which every frame read has 99 agents in 100 in one family."""
    since = None
    for it in range(0, last, step):
        f = frame(folder, 2 * it + 1)
        if f is None or not f.get("family_ids"):
            continue
        count = np.unique(f["family_ids"], return_counts=True)[1]
        if count.max() / count.sum() >= 0.99:
            since = it if since is None else since
        else:
            since = None
    return since


PAIRS = ((500, 5000), (5000, 10000), (10000, 15000), (15000, 20000), (10000, 20000))


def carried(run_id, last):
    """For each pair of kept worlds the run reached: the later world's agents whose brain was already there, and who
    were already there themselves."""
    out = {}
    for early, late in PAIRS:
        if late > last:
            continue
        a, b = gol_store.kept_world(run_id, early), gol_store.kept_world(run_id, late)
        brains, agents = set(np.asarray(a["brain_ids"]).tolist()), set(np.asarray(a["ids"]).tolist())
        out[f"{late} v {early}"] = {
            "brain": float(np.mean([x in brains for x in np.asarray(b["brain_ids"]).tolist()])),
            "agent": float(np.mean([x in agents for x in np.asarray(b["ids"]).tolist()]))}
    return out


if __name__ == "__main__":
    result = {}
    for spec in gol_plan.experiment_runs("E46"):
        if spec.condition not in ARMS:
            continue
        folder = os.path.join(gol_store.run_dir(spec.run_id), "frames")
        last = gol_store.load_meta(spec.run_id)["iteration"]
        label = f"{spec.condition}, seed {spec.run_id.rsplit('-s', 1)[1]}"
        rows = {m: window(folder, m) for m in MOMENTS if m + SPAN <= last}
        entry = {"run": spec.run_id, "ended_at": last, "windows": {str(m): r for m, r in rows.items()}}
        print(f"{label} ({spec.run_id}), played to {last:,}", flush=True)
        if spec.condition == ARMS[0]:
            entry["one_family_from"] = one_family_from(folder, last)
            print(f"  one family holds 99 agents in 100 from iteration {entry['one_family_from']:,} on")
        for m, r in rows.items():
            if r is None:
                print(f"  {m:6,}: frames missing")
                continue
            fam = f"families {r['families']:4.1f}, largest {r['largest']:.3f}, " if "families" in r else ""
            print(f"  {m:6,}: agents {r['agents']:6.0f}, {fam}other brain after the game {r['other_brain']:.4f}, "
                  f"lost in the game {r['lost']:.4f}, starved in reproduction {r['starved']:.3f}, "
                  f"births {r['births']:.3f} of which alive after the phase {r['alive'] if r['alive'] is not None else 0:.3f}, "
                  f"median age {r['age']:.0f}, Gini {r['gini']:.2f}", flush=True)
        entry["carried"] = carried(spec.run_id, last)
        for pair, c in entry["carried"].items():
            late, early = pair.split(" v ")
            print(f"  of the agents of {int(late):,}: {c['brain']:.1%} have a brain that was there at {int(early):,}, "
                  f"{c['agent']:.1%} were there themselves", flush=True)
        result[label] = entry
    with open(os.path.join(HERE, "pools.json"), "w") as f:
        json.dump(result, f, indent=1)
